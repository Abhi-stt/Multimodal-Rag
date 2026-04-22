# MultiModel RAG System

A Retrieval-Augmented Generation (RAG) system that can ingest and answer questions from **documents**, **images**, and **videos** — all through a single conversational interface.

Upload a PDF, a screenshot, or a screen recording, then ask questions about them in natural language. The system retrieves the most relevant content and generates accurate answers using a local LLM.

**Optional CPU-optimized path:** you can run embeddings through an **ONNX** model (exported with **Hugging Face Optimum**) and store vectors in **FAISS** on disk instead of Sentence Transformers + Qdrant. Scripts are included to **quantize** (dynamic INT8), **compare FP32 vs INT8 quality**, and **benchmark** end-to-end latency (tokenize → embed → search) with percentile reports.

## Current implementation status (Apr 2026)

The following is implemented in this repository:

- FP32 ONNX export from sentence-transformer models via Optimum (`scripts/export_onnx.py`)
- Dynamic INT8 quantization via ONNX Runtime (`scripts/quantize_onnx.py`)
- FP32 vs INT8 quality/latency validation with pass/fail gating (`scripts/evaluate_embeddings.py`)
- FAISS CPU indexing for Flat and IVF (`scripts/build_faiss_index.py`)
- End-to-end latency profiling from tokenization through retrieval (`scripts/benchmark_pipeline.py`)

Latest benchmark artifacts in `reports/` currently show:

- `benchmark_pipeline.csv`: end-to-end P99 around `5.73 ms` on a laptop-class CPU (`Darwin arm64`) with `all-MiniLM-L6-v2`, ONNX + FAISS Flat, corpus size `10,000`
- `eval_embeddings.csv`: FP32 vs INT8 comparison generated on corpus size `5,000`, including drift, overlap, and speedup columns

For deeper technical details and design rationale, see `TECHNICAL_README.md`.

---

## Features

- **Document Ingestion** — Upload `.txt`, `.pdf`, `.docx`, `.csv`, `.md`, `.html`, and other formats. Text is extracted, chunked, embedded, and stored for retrieval.
- **Image Understanding** — Upload images (`.jpg`, `.png`, `.webp`). LLaVA (multimodal vision model) generates detailed descriptions, and OCR extracts on-screen text (ideal for diagrams, charts, screenshots).
- **Video Processing** — Upload videos (`.mp4`, `.wav`, `.mp3`). Audio is transcribed via Whisper. For silent screen recordings, keyframes are extracted and OCR reads on-screen text.
- **Conversational Chat** — Ask follow-up questions in a persistent chat interface. Filter answers by specific source files.
- **Source Management** — View upload history, select sources to query, and remove sources you no longer need.
- **Fully Local** — Runs entirely on your machine. No data leaves your system. Uses Ollama for LLM inference. Vectors can live in **Qdrant** (default) or **FAISS + SQLite** when you enable the fast path.
- **Pluggable embeddings & vector store** — Default: Sentence Transformers + Qdrant. Optional: **ONNX Runtime** (FP32 or INT8) + **FAISS** for lower-latency CPU retrieval; see [CPU ONNX + FAISS pipeline](#cpu-onnx--faiss-pipeline-optional).

---

## Architecture

High level: Streamlit talks to FastAPI; ingestion produces text chunks; chunks are embedded and indexed; questions retrieve context and are answered with Ollama.

**Default stack (Qdrant + Sentence Transformers)**

```
                    ┌──────────────┐
                    │  Streamlit   │
                    │   Frontend   │
                    └──────┬───────┘
                           │ HTTP
                    ┌──────▼───────┐
                    │   FastAPI    │
                    │   Backend    │
                    └──────┬───────┘
                           │
          ┌────────────────┼────────────────┐
          │                │                │
   ┌──────▼──────┐  ┌─────▼──────┐  ┌──────▼──────┐
   │  Document   │  │   Image    │  │   Video     │
   │  Ingestion  │  │  Ingestion │  │  Ingestion  │
   └──────┬──────┘  └─────┬──────┘  └──────┬──────┘
          └────────────────┼────────────────┘
                           │
                  ┌────────▼────────┐
                  │ Text embeddings │
                  │ (ST or ONNX)    │
                  └────────┬────────┘
                           │
                  ┌────────▼────────┐
                  │ Qdrant or FAISS │
                  │  + metadata     │
                  └────────┬────────┘
                           │
                  ┌────────▼────────┐
                  │  Ollama LLM     │
                  └─────────────────┘
```

Configure backends with `EMBEDDING_BACKEND`, `VECTOR_BACKEND`, and related `.env` variables (see [Configuration](#configuration)).

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| **Backend API** | FastAPI + Uvicorn |
| **Frontend** | Streamlit |
| **Vector database** | **Qdrant** (local files, default) or **FAISS** + SQLite (`VECTOR_BACKEND`) |
| **Embeddings** | **Sentence Transformers** (default) or **ONNX Runtime** (`EMBEDDING_BACKEND`); model id via `EMBEDDING_MODEL` (e.g. `sentence-transformers/all-MiniLM-L6-v2`, `BAAI/bge-small-en-v1.5`) |
| **ONNX export** | Hugging Face **Optimum** (`ORTModelForFeatureExtraction`, export to ONNX) |
| **INT8 quantization** | **ONNX Runtime** dynamic quantization (`scripts/quantize_onnx.py`) |
| **LLM** | Ollama (e.g. llama3.2) |
| **Image understanding** | LLaVA via Ollama |
| **OCR** | Tesseract (pytesseract) |
| **Audio transcription** | faster-whisper |
| **Document parsing** | unstructured |
| **Chunking** | LangChain RecursiveCharacterTextSplitter (sizes tuned for standard vs ONNX/FAISS fast path in `app/chunking.py`) |

**Dependency profiles**

- **`requirements.txt`** — Full app (ingestion, Streamlit, LangChain, Qdrant, ONNX/FAISS tooling, etc.).
- **`requirements-benchmark.txt`** — Minimal set to run export, quantization, embedding evaluation, and pipeline benchmarks without the full UI stack.

---

## Project structure

```
RAG_Multimodel/
├── app/
│   ├── config.py                  # Env-driven settings (backends, paths, chunk sizes)
│   ├── main.py                  # FastAPI app
│   ├── chunking.py              # Chunk sizes for standard vs fast path
│   ├── Ingestion/               # Document / image / video ingest
│   ├── embeddings/
│   │   ├── text_embedding.py    # ST vs ONNX dispatch
│   │   └── onnx_embedder.py     # Tokenizer → ORT → mean pool → L2 norm
│   ├── llm/                     # Ollama generation
│   ├── retrieval/               # Retriever + FAISS helper entry
│   ├── vectorstore/
│   │   ├── qdrant_client.py
│   │   └── faiss_store.py       # FAISS index + SQLite metadata
│   └── benchmarks/
│       └── profile_cpu_pipeline.py
├── scripts/
│   ├── export_onnx.py           # Optimum → FP32 ONNX (+ sanity checks)
│   ├── quantize_onnx.py         # ORT dynamic INT8 weights
│   ├── evaluate_embeddings.py   # FP32 vs INT8 quality/latency gates
│   ├── benchmark_pipeline.py    # E2E latency percentiles + P99 pass/fail gate
│   ├── build_faiss_index.py     # Offline Flat/IVF FAISS builder
│   └── generate_benchmark_corpus.py
├── benchmark_corpora/           # Sample JSONL for benchmarks
├── reports/                     # CSV output from eval / benchmark scripts
├── artifacts/models/            # Exported ONNX (gitignored where appropriate)
├── faiss_data/                  # FAISS index + SQLite (local, gitignored)
├── streamlit_app.py
├── requirements.txt
├── requirements-benchmark.txt
├── env.example                  # Documented env template
└── README.md
```

---

## Prerequisites

- **Python 3.11+**
- **Ollama** — Install from [ollama.com](https://ollama.com) and pull the required models:
  ```bash
  ollama pull llama3.2
  ollama pull llava
  ```
- **Tesseract OCR** — Required for image/video text extraction:
  ```bash
  # macOS
  brew install tesseract

  # Ubuntu/Debian
  sudo apt install tesseract-ocr
  ```
- **FFmpeg** — Required for video processing:
  ```bash
  # macOS
  brew install ffmpeg

  # Ubuntu/Debian
  sudo apt install ffmpeg
  ```

---

## Installation

1. **Clone the repository** and enter the project directory (folder name may be `RAG_Multimodel` or similar):
   ```bash
   git clone <repository-url>
   cd RAG_Multimodel
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv myenv
   source myenv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   For **benchmark / ONNX tooling only**, you can use:
   ```bash
   pip install -r requirements-benchmark.txt
   ```

4. **Configure environment** — Copy `env.example` to `.env` and adjust:
   ```bash
   cp env.example .env
   ```
   Defaults in code lean toward **`sentence-transformers/all-MiniLM-L6-v2`** and **Qdrant**; `env.example` documents **ONNX**, **FAISS**, and optional **BAAI/bge-small-en-v1.5**.

---

## CPU ONNX + FAISS pipeline (optional)

This is the **low-latency CPU path**: same ingestion and chat flow, but embeddings run in **ONNX Runtime** and vectors live in **FAISS** (with SQLite for chunk metadata).

### What it does

| Step | What happens |
|------|----------------|
| **1. Export FP32 ONNX** | `scripts/export_onnx.py` uses **Optimum** `ORTModelForFeatureExtraction.from_pretrained(..., export=True)` for your `EMBEDDING_MODEL`. The graph outputs **last hidden states**; **mean pooling and L2 normalization** run in Python (`onnx_embedder.py`) for a small, predictable runtime. |
| **2. Optional INT8** | `scripts/quantize_onnx.py` applies **ONNX Runtime dynamic** quantization (weights to QUInt8). FP32 and INT8 models are selected via `ONNX_MODEL_PATH` in `.env`. |
| **3. Quality check** | `scripts/evaluate_embeddings.py` compares FP32 vs INT8: mean **1 − cosine**, **top-k neighbor overlap**, FP32/INT8 wall-time, and optional pass/fail thresholds (`--max-drift`, `--min-overlap`, `--require-int8-faster`). Writes `reports/eval_embeddings.csv` and exits non-zero on failure. |
| **4. FAISS index** | Runtime ingest store (`app/vectorstore/faiss_store.py`) supports **`flat`**, **`hnsw`**, and **`auto`** for online updates. For trained IVF, use offline builder `scripts/build_faiss_index.py --index-type ivf` on your corpus and persist index + SQLite metadata. |
| **5. Latency profiling** | `scripts/benchmark_pipeline.py` times **tokenize → ORT → pool/norm → FAISS search** with **Flat or IVF** and reports **P50 / P95 / P99**. Includes reproducible pass/fail gating (`--target-p99-ms`, `--min-corpus`, `--runs`) and optional ORT thread sweep. Results go to `reports/benchmark_pipeline.csv`. |
| **6. Upload-triggered refresh (optional)** | When `AUTO_RUN_REPORTS_ON_UPLOAD=true`, each successful upload endpoint triggers a background task that rebuilds a runtime corpus from indexed chunks and refreshes `reports/benchmark_pipeline.csv` automatically. If `model_int8_dynamic.onnx` exists beside `ONNX_MODEL_PATH`, it also refreshes `reports/eval_embeddings.csv`. |

### Typical workflow

1. Set `EMBEDDING_MODEL` to the Hugging Face id you want (e.g. `sentence-transformers/all-MiniLM-L6-v2` or `BAAI/bge-small-en-v1.5`).
2. Export: `python scripts/export_onnx.py --model <same-id> --outdir ./artifacts/models/<name>_fp32_onnx`
3. (Optional) Quantize: `python scripts/quantize_onnx.py --input .../model.onnx`
4. (Optional) Evaluate with quality gates: `python scripts/evaluate_embeddings.py --fp32 ... --int8 ... --max-drift 0.03 --min-overlap 0.85 --require-int8-faster`
5. Build FAISS index:
   - Flat: `python scripts/build_faiss_index.py --onnx .../model.onnx --corpus ... --index-type flat`
   - IVF: `python scripts/build_faiss_index.py --onnx .../model.onnx --corpus ... --index-type ivf --ivf-nlist 2048`
6. Benchmark with latency gate: `python scripts/benchmark_pipeline.py --onnx .../model.onnx --corpus ... --index-type flat --target-p99-ms 50 --min-corpus 1000 --runs 3` (add `--sweep-threads` to search thread configs).
7. In `.env`: `EMBEDDING_BACKEND=onnx`, `VECTOR_BACKEND=faiss`, `ONNX_MODEL_PATH=...`, and FAISS paths as in `env.example`.

---

## Running the application

You need **two terminals**:

**Terminal 1 — FastAPI backend**
```bash
source myenv/bin/activate
uvicorn app.main:app --reload
```
The API starts at `http://localhost:8000`. The first run may download embedding weights (size depends on `EMBEDDING_MODEL`).

**Terminal 2 — Streamlit frontend**
```bash
source myenv/bin/activate
streamlit run streamlit_app.py
```
Opens the UI at `http://localhost:8501`.

Ensure **Ollama** is running (`ollama serve` or the desktop app).

---

## API endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check |
| `GET` | `/sources` | List all uploaded sources grouped by type |
| `POST` | `/upload/document` | Upload a document (multipart form) |
| `POST` | `/upload/image` | Upload an image (multipart form) |
| `POST` | `/upload/video` | Upload a video (multipart form) |
| `POST` | `/ask` | Ask a question (JSON: `question`, `source?`, `content_type?`) |
| `POST` | `/delete_source` | Remove a source and its vectors (JSON: `source`) |

---

## How it works

### Ingestion pipeline

1. **Documents** — Parsed with `unstructured`, split into chunks (sizes from `STANDARD_*` or `FAST_*` when using the ONNX/FAISS path — see `app/chunking.py`), embedded, and stored in the configured vector backend.

2. **Images** — LLaVA analyzes the image; Tesseract adds exact text. The combined text is embedded and stored.

3. **Videos** — Whisper transcribes audio; keyframes are OCR’d. Combined text is chunked and stored.

### Retrieval and generation

1. The user question is embedded with the **same backend** as ingestion (`sentence_transformers` or `onnx`).
2. **Qdrant** or **FAISS** returns the top relevant chunks (cosine-style similarity: L2-normalized vectors with inner product in the FAISS path).
3. Optional filtering by source or content type.
4. Retrieved chunks are passed to the Ollama LLM for a grounded answer.

---

## Configuration

Copy **`env.example`** to **`.env`** for the full list. Important variables:

| Variable | Role |
|----------|------|
| `VECTOR_BACKEND` | `qdrant` (default) or `faiss` |
| `EMBEDDING_BACKEND` | `sentence_transformers` (default) or `onnx` |
| `EMBEDDING_MODEL` | Hugging Face model id (used for ST and for tokenizer + export) |
| `ONNX_MODEL_PATH` | Path to `model.onnx` (FP32 or dynamic INT8 artifact) |
| `AUTO_RUN_REPORTS_ON_UPLOAD` | If `true`, runs report refresh after each successful upload (requires `EMBEDDING_BACKEND=onnx`) |
| `FAISS_DATA_DIR`, `FAISS_INDEX_FILE`, `FAISS_SQLITE_PATH` | On-disk FAISS index and metadata DB |
| `FAISS_INDEX_TYPE` | `auto`, `flat`, or `hnsw` for online ingest (`ivf` requires offline training/build script) |
| `FAISS_EXPECTED_CHUNKS` | Hints `auto` when creating a **new** empty index |
| `EMBED_MAX_LENGTH` | Max sequence length for tokenizer / ONNX (latency-sensitive) |
| `ORT_INTRA_OP_NUM_THREADS`, `ORT_INTER_OP_NUM_THREADS` | Optional ORT CPU thread caps |
| `QDRANT_PATH`, `QDRANT_COLLECTION_NAME` | Local Qdrant storage when `VECTOR_BACKEND=qdrant` |
| `OLLAMA_HOST`, `OLLAMA_CHAT_URL`, `OLLAMA_MODEL`, `VISION_MODEL` | Ollama endpoints and models |
| `WHISPER_MODEL`, `UPLOAD_DIR` | Whisper size and upload directory |

---

## Deliverables checklist

This maps directly to the optimization deliverables for this project:

- **Export sentence-transformer to ONNX**: done (`scripts/export_onnx.py`, Optimum export path)
- **Apply INT8 quantization and validate vs FP32**: done for dynamic INT8 (`scripts/quantize_onnx.py`, `scripts/evaluate_embeddings.py`)
- **Build FAISS CPU index for corpus scale**: done (Flat + IVF in `scripts/build_faiss_index.py`; runtime Flat/HNSW/Auto in `app/vectorstore/faiss_store.py`)
- **Profile tokenize → embed → retrieve latency and target sub-50ms P99**: done (`scripts/benchmark_pipeline.py`, report artifact in `reports/benchmark_pipeline.csv`)
- **Deliver clean documented Python code with minimal benchmark dependency profile**: done (`requirements-benchmark.txt`, `TECHNICAL_README.md`, script-level docstrings)

Notes:

- Static quantization is not currently included in scripts; dynamic INT8 is the implemented path.
- Retrieval benchmark covers embedding+search path; OCR/LLM generation latency is intentionally out of scope for this specific CPU path benchmark.

---

## Test results (current run artifacts)

These values are from the checked-in CSV artifacts under `reports/`.

### 1) End-to-end latency benchmark (`reports/benchmark_pipeline.csv`)

- Model: `sentence-transformers/all-MiniLM-L6-v2`
- Runtime path: ONNX Runtime + FAISS Flat (`index_type=flat`)
- Machine: `Darwin arm64`, Python `3.11.8`
- Corpus size: `10,000`, queries: `1,000`, max length: `256`

Measured latency:

- Tokenize P99: `0.411 ms`
- ONNX inference P99: `4.475 ms`
- Pool+normalize P99: `0.180 ms`
- FAISS search P99: `0.784 ms`
- **End-to-end P99: `5.726 ms`** (target: `< 50 ms`, **PASS**)

### 2) FP32 vs INT8 embedding validation (`reports/eval_embeddings.csv`)

- Model: `sentence-transformers/all-MiniLM-L6-v2`
- Corpus size: `5,000`
- FP32 ONNX: `artifacts/models/minilm_fp32_onnx/model.onnx`
- INT8 ONNX: `artifacts/models/minilm_fp32_onnx/model_int8_dynamic.onnx`

Measured quality/latency:

- Mean embedding drift (`1 - cosine`): `0.022477` (gate max in script examples: `0.03`)
- Mean top-k overlap (`k=10`): `0.5856`
- FP32 encode wall time: `11.3068 s`
- INT8 encode wall time: `6.8062 s`
- INT8 speedup vs FP32: `1.6613x`
- Quality pass: `1`, latency pass: `1`, overall pass: `1`

### Repro commands

```bash
# Re-run latency benchmark
python scripts/benchmark_pipeline.py \
  --onnx artifacts/models/minilm_fp32_onnx/model.onnx \
  --corpus benchmark_corpora/corpus_10000.jsonl \
  --index-type flat \
  --target-p99-ms 50 \
  --min-corpus 1000 \
  --runs 1

# Re-run FP32 vs INT8 validation
python scripts/evaluate_embeddings.py \
  --fp32 artifacts/models/minilm_fp32_onnx/model.onnx \
  --int8 artifacts/models/minilm_fp32_onnx/model_int8_dynamic.onnx \
  --corpus benchmark_corpora/corpus_5000.jsonl
```

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError: No module named '_lzma'` | Python built without lzma. Reinstall Python with xz support (e.g. `brew install xz` and a fresh pyenv build). |
| `404` from Ollama | Wrong model name. Run `ollama list` and align `OLLAMA_MODEL` / `VISION_MODEL` with `.env`. |
| Video upload and “no audio” | Silent screen recordings are handled via keyframe OCR. |
| Slow first startup | Embedding / vision weights download on first use; later runs use the cache. |
| Qdrant “already accessed” | Another process holds the DB; stop other app instances and retry. |
| ONNX model not found | Run `scripts/export_onnx.py` and set `ONNX_MODEL_PATH` to the produced `model.onnx`. |
| OpenMP / FAISS warnings on macOS | The repo sets `KMP_DUPLICATE_LIB_OK` where needed for ORT + FAISS; if issues persist, try the thread sweep in `benchmark_pipeline.py`. |

---

## License

This project is for educational and personal use.
