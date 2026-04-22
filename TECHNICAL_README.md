# Technical README: ONNX + FAISS CPU Update

This document explains, in technical depth, how the new CPU optimization update is implemented and how it integrates with the existing `RAG_Multimodel` project.

It covers:
- the implementation path (`FP32 ONNX -> optional INT8 -> evaluation -> benchmark -> runtime integration`)
- mathematical derivation of embedding and retrieval behavior
- pass/fail quality and latency gates
- file-by-file integration points in the codebase

---

## 1) Update Scope and Intent

The update introduces a CPU-optimized retrieval path while preserving the existing multimodal RAG architecture:

- **Existing default path (unchanged):** Sentence Transformers + Qdrant
- **New optional fast path:** ONNX Runtime embeddings + FAISS index (with SQLite metadata)

The goal is to reduce query latency and keep behavior close to baseline embedding quality through measurable gates.

Primary implementation files:
- `scripts/export_onnx.py`
- `scripts/quantize_onnx.py`
- `scripts/evaluate_embeddings.py`
- `scripts/benchmark_pipeline.py`
- `scripts/build_faiss_index.py`
- `app/embeddings/onnx_embedder.py`
- `app/benchmarks/profile_cpu_pipeline.py`

---

## 2) End-to-End Technical Flow

### Stage A: FP32 ONNX export

`scripts/export_onnx.py` uses Optimum ONNX Runtime export:

- Loads model by Hugging Face ID (`--model`)
- Exports feature extraction graph to ONNX (`last_hidden_state` output)
- Saves to `--outdir/model.onnx`
- Verifies ONNX runtime execution against PyTorch output
- Optionally compares pooled+normalized ONNX embeddings to SentenceTransformer embeddings on sample texts

Design choice:
- Keep **pooling + normalization in Python** (`onnx_embedder.py`) rather than hardcoding in graph.
- This keeps runtime behavior explicit, inspectable, and easier to benchmark by component.

### Stage B: Optional INT8 quantization

`scripts/quantize_onnx.py` applies ORT dynamic quantization:

- Input: FP32 ONNX
- Output: `model_int8_dynamic.onnx` (default sibling path)
- Weight type configurable: `quint8` (default) or `qint8`

Dynamic quantization trades small representation changes for better CPU throughput and reduced model size.

### Stage C: Quality + latency acceptance check

`scripts/evaluate_embeddings.py` compares FP32 and INT8:

- Computes corpus embeddings with both models
- Computes **mean embedding drift** using `mean(1 - cosine(fp32_i, int8_i))`
- Computes **top-k overlap** between FP32 and INT8 neighborhood rankings
- Measures wall-time encode latency for both
- Writes `reports/eval_embeddings.csv`
- Exits non-zero if gates fail

Gate controls:
- `--max-drift` (default `0.03`)
- `--min-overlap` (default `0.85`)
- `--require-int8-faster` (optional strict latency gate)

### Stage D: Retrieval index build

Two index build modes exist:

- Runtime online path (inside app FAISS store): flat/hnsw/auto
- Offline corpus builder (`scripts/build_faiss_index.py`): flat or trained ivf

Offline builder steps:
- Parse corpus JSONL into text list
- Embed via ONNX
- Normalize vectors
- Build index:
  - `flat`: exact inner-product search
  - `ivf`: `IndexIVFFlat` with train/add and ID mapping
- Persist FAISS index + SQLite metadata

### Stage E: Component and E2E latency benchmark

`scripts/benchmark_pipeline.py` benchmarks:
- tokenize
- ONNX inference
- pool + normalize
- FAISS search
- end-to-end query latency

Output:
- P50/P95/P99 per stage and E2E
- CSV report `reports/benchmark_pipeline.csv`
- optional thread sweep (`--sweep-threads`)
- pass/fail against `--target-p99-ms` with minimum corpus-size guard

---

## 3) Mathematical Derivation

### 3.1 Token-level output to sentence embedding

Given transformer output `H in R^(B x T x D)` and attention mask `M in {0,1}^(B x T)`:

1. Mask expansion:
- `M_exp = expand(M, axis=-1)` gives shape `B x T x 1`

2. Mean pooling:
- `S = sum(H * M_exp, axis=1)` gives `B x D`
- `L = sum(M, axis=1, keepdims=True)` gives `B x 1`
- `E_raw = S / clip(L, 1e-9, inf)`

3. L2 normalization:
- `E = E_raw / clip(||E_raw||_2, 1e-12, inf)`

This is exactly the behavior in `app/embeddings/onnx_embedder.py`.

### 3.2 Cosine similarity via inner product

For normalized vectors `u` and `v`:
- `cos(u, v) = u^T v`

Therefore FAISS `IndexFlatIP` (inner product) over L2-normalized vectors is equivalent to cosine similarity ranking.

### 3.3 Embedding drift metric

For each sample `i`:
- `drift_i = 1 - cos(E_fp32_i, E_int8_i)`

Aggregate drift:
- `mean_drift = (1/N) * sum_i drift_i`

Lower values indicate quantized vectors are close to FP32 vectors.

### 3.4 Top-k overlap metric

For a query `q`, let:
- `A_k(q)` = top-k IDs from FP32 ranking
- `B_k(q)` = top-k IDs from INT8 ranking

Per-query overlap:
- `overlap_k(q) = |A_k(q) intersect B_k(q)| / k`

Reported metric:
- `mean_overlap = mean_q overlap_k(q)`

High overlap implies retrieval consistency even if numeric vectors differ slightly.

### 3.5 Tail-latency gate

For run-level query latencies `L = {l_1, ..., l_n}`:
- compute percentile `P99(L)`

With repeated runs:
- compute median of run-level P99 values
- compare to target (`--target-p99-ms`)

This gives a robust acceptance check against noisy one-off measurements.

---

## 4) How It Integrates with Existing Project

### Embedding backend integration

Existing app embedding dispatch already supports multiple backends.  
This update adds/uses `OnnxEmbedder` as a production embedding path with:
- tokenizer from same model ID
- ONNX Runtime session with configurable thread settings
- timing decomposition for profiling scripts

### Vector backend integration

Existing retrieval can use Qdrant or FAISS.  
This update strengthens FAISS workflow with:
- normalized-vector cosine-equivalent search
- offline index build for larger corpora (including IVF)
- metadata persistence in SQLite for chunk/source reconstruction

### Ingestion/retrieval compatibility

No change in conceptual RAG loop:
- ingest -> chunk -> embed -> index
- ask -> embed query -> retrieve top-k -> answer with LLM

Only embedding/index internals change when fast path is enabled.

### Environment-level switching

Fast path is enabled by environment configuration:
- `EMBEDDING_BACKEND=onnx`
- `VECTOR_BACKEND=faiss`
- `ONNX_MODEL_PATH=<path to FP32 or INT8 ONNX>`

This keeps existing project behavior backward-compatible.

---

## 5) Script Contracts and Outputs

### `scripts/export_onnx.py`
- Inputs: `--model`, `--outdir`
- Output artifact: `model.onnx`
- Validation: ORT forward-pass sanity and optional ST cosine comparison

### `scripts/quantize_onnx.py`
- Inputs: `--input`, `--output`, `--weight-type`
- Output artifact: INT8 dynamic ONNX file

### `scripts/evaluate_embeddings.py`
- Inputs: `--fp32`, `--int8`, corpus/gates options
- Output report: `reports/eval_embeddings.csv`
- Exit code: non-zero when quality/latency gate fails

### `scripts/build_faiss_index.py`
- Inputs: `--onnx`, `--corpus`, index config
- Outputs: FAISS index file + SQLite metadata DB

### `scripts/benchmark_pipeline.py`
- Inputs: ONNX path, corpus, search/index and gate settings
- Output report: `reports/benchmark_pipeline.csv`
- Exit code: non-zero when P99 gate fails

### `app/benchmarks/profile_cpu_pipeline.py`
- Reusable helper functions for timing decomposition in scripts/tests

---

## 6) Recommended Validation Workflow (Practical)

1. Export FP32 ONNX from your active `EMBEDDING_MODEL`.
2. Quantize to INT8 dynamic.
3. Run embedding evaluation and confirm drift/overlap gates.
4. Build FAISS index (flat first; ivf for larger corpora).
5. Run benchmark with realistic corpus size and P99 target.
6. Switch `.env` to ONNX+FAISS and test end-to-end API behavior.

If step 3 fails:
- reduce quantization aggressiveness or remain FP32
- increase max length consistency checks
- inspect model-specific tokenizer behavior

If step 5 fails:
- run `--sweep-threads`
- tune `EMBED_MAX_LENGTH`
- tune FAISS index type and IVF parameters

---

## 7) Why This Update Is Safe for Existing Architecture

- It is **opt-in** via environment variables.
- It preserves existing ingestion and response generation interfaces.
- It introduces measurable acceptance criteria (quality + latency), not only anecdotal speed claims.
- It keeps index/search mathematics consistent (cosine-equivalent normalized IP).
- It separates artifact build/validation scripts from runtime API code, reducing deployment risk.

---

## 8) Known Trade-offs

- INT8 speedup is workload and CPU dependent; some machines may show neutral or small gains.
- IVF can reduce latency but may reduce recall unless `nlist/nprobe` are tuned.
- Benchmark scripts isolate embedding+search and do not include OCR/LLM generation latency.
- Keeping pooling in Python improves transparency but adds a small post-processing step.

---

## 9) Quick Command Reference

```bash
# 1) Export FP32 ONNX
python scripts/export_onnx.py \
  --model sentence-transformers/all-MiniLM-L6-v2 \
  --outdir artifacts/models/minilm_fp32_onnx

# 2) Quantize to INT8 dynamic
python scripts/quantize_onnx.py \
  --input artifacts/models/minilm_fp32_onnx/model.onnx

# 3) Evaluate FP32 vs INT8
python scripts/evaluate_embeddings.py \
  --fp32 artifacts/models/minilm_fp32_onnx/model.onnx \
  --int8 artifacts/models/minilm_fp32_onnx/model_int8_dynamic.onnx \
  --corpus benchmark_corpora/corpus_5000.jsonl \
  --max-drift 0.03 \
  --min-overlap 0.85 \
  --require-int8-faster

# 4) Benchmark pipeline
python scripts/benchmark_pipeline.py \
  --onnx artifacts/models/minilm_fp32_onnx/model_int8_dynamic.onnx \
  --corpus benchmark_corpora/corpus_5000.jsonl \
  --index-type flat \
  --target-p99-ms 50 \
  --min-corpus 1000 \
  --runs 3
```

