#!/usr/bin/env python3
"""
End-to-end CPU benchmark: tokenize -> ONNX -> pool/norm -> FAISS search.
Does not include upload parsing, OCR, or LLM generation.
Supports pass/fail latency gating for reproducible CI checks.
"""

from __future__ import annotations

import os

# FAISS + ORT + NumPy may each link OpenMP on macOS; allow process to continue.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import csv
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import faiss
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.embeddings.onnx_embedder import OnnxEmbedder  # noqa: E402


def _percentile(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    k = (len(xs) - 1) * (p / 100.0)
    f = int(np.floor(k))
    c = int(np.ceil(k))
    if f == c:
        return float(xs[f])
    return float(xs[f] + (xs[c] - xs[f]) * (k - f))


def build_flat_ip_index(vectors: np.ndarray) -> faiss.Index:
    x = vectors.astype(np.float32).copy()
    faiss.normalize_L2(x)
    index = faiss.IndexFlatIP(x.shape[1])
    index.add(x)
    return index


def build_ivf_ip_index(vectors: np.ndarray, nlist: int, nprobe: int) -> faiss.Index:
    x = vectors.astype(np.float32).copy()
    faiss.normalize_L2(x)
    dim = x.shape[1]
    quantizer = faiss.IndexFlatIP(dim)
    index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
    if x.shape[0] < nlist:
        raise SystemExit(
            f"Corpus has {x.shape[0]} vectors but nlist={nlist}. "
            "Use smaller nlist or larger corpus."
        )
    index.train(x)
    index.add(x)
    index.nprobe = nprobe
    return index


def bench_one_config(
    model: str,
    onnx_path: Path,
    texts: list[str],
    max_length: int,
    top_k: int,
    queries: int,
    warmup: int,
    intra: int | None,
    inter: int | None,
    index_type: str,
    ivf_nlist: int,
    ivf_nprobe: int,
) -> dict[str, float]:
    emb = OnnxEmbedder(
        model,
        onnx_path,
        max_length=max_length,
        intra_op_num_threads=intra,
        inter_op_num_threads=inter,
    )
    corpus_emb = emb.encode(texts)
    if index_type == "flat":
        index = build_flat_ip_index(corpus_emb)
    elif index_type == "ivf":
        index = build_ivf_ip_index(corpus_emb, ivf_nlist, ivf_nprobe)
    else:
        raise SystemExit(f"Unsupported index type: {index_type}")

    for t in texts[:warmup]:
        emb.encode(t)

    tok_t, onnx_t, pool_t, faiss_t, total_t = [], [], [], [], []
    qn = min(queries, len(texts))
    for i in range(qn):
        qtext = texts[i]
        t_all0 = time.perf_counter()
        v, parts = emb.encode(qtext, return_timings=True)  # type: ignore[union-attr]
        t_mid = time.perf_counter()
        qv = v.astype(np.float32).copy()
        faiss.normalize_L2(qv)
        _, _ids = index.search(qv, top_k)
        t_all1 = time.perf_counter()
        tok_t.append(parts["tokenize_s"])
        onnx_t.append(parts["onnx_s"])
        pool_t.append(parts["pool_norm_s"])
        faiss_t.append(t_all1 - t_mid)
        total_t.append(t_all1 - t_all0)

    def stats(name: str, arr: list[float]) -> dict[str, float]:
        return {
            f"{name}_p50_ms": _percentile(arr, 50) * 1000,
            f"{name}_p95_ms": _percentile(arr, 95) * 1000,
            f"{name}_p99_ms": _percentile(arr, 99) * 1000,
        }

    out: dict[str, float] = {
        "intra": float(intra or -1),
        "inter": float(inter or -1),
        "n_corpus": float(len(texts)),
        "n_queries": float(qn),
    }
    for k, v in stats("tokenize", tok_t).items():
        out[k] = v
    for k, v in stats("onnx", onnx_t).items():
        out[k] = v
    for k, v in stats("pool_norm", pool_t).items():
        out[k] = v
    for k, v in stats("faiss", faiss_t).items():
        out[k] = v
    for k, v in stats("e2e", total_t).items():
        out[k] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, default=ROOT / "benchmark_corpora" / "small.jsonl")
    ap.add_argument("--queries", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--sweep-threads", action="store_true")
    ap.add_argument("--index-type", choices=["flat", "ivf"], default="flat")
    ap.add_argument("--ivf-nlist", type=int, default=1024)
    ap.add_argument("--ivf-nprobe", type=int, default=16)
    ap.add_argument(
        "--target-p99-ms",
        type=float,
        default=50.0,
        help="Fail if best e2e_p99_ms is above this threshold.",
    )
    ap.add_argument(
        "--min-corpus",
        type=int,
        default=1000,
        help="Fail if corpus size is below this count (avoids tiny-corpus optimism).",
    )
    ap.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Number of repeated benchmark runs per thread config.",
    )
    args = ap.parse_args()

    texts: list[str] = []
    if args.corpus.is_file():
        for line in args.corpus.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                texts.append(json.loads(line)["text"])
            except json.JSONDecodeError:
                texts.append(line)
    else:
        texts = [
            f"benchmark sentence {i} about energy markets logistics and risk"
            for i in range(5000)
        ]

    machine = f"{platform.system()} {platform.machine()} py={platform.python_version()}"
    rows: list[dict[str, object]] = []

    if len(texts) < args.min_corpus:
        raise SystemExit(
            f"Corpus too small for trustworthy latency checks: {len(texts)} < {args.min_corpus}"
        )

    if args.sweep_threads:
        cand = [(1, 1), (2, 1), (4, 1), (1, 2), (4, 2), (8, 1)]
    else:
        cand = [(None, None)]

    best_p99 = None
    best_row = None
    for intra, inter in cand:
        run_metrics: list[dict[str, float]] = []
        for run_idx in range(args.runs):
            r = bench_one_config(
                args.model,
                args.onnx,
                texts,
                args.max_length,
                args.top_k,
                args.queries,
                args.warmup,
                intra,
                inter,
                args.index_type,
                args.ivf_nlist,
                args.ivf_nprobe,
            )
            r["run_idx"] = float(run_idx)
            run_metrics.append(r)
            rows.append(
                {
                    **r,
                    "model": args.model,
                    "onnx": str(args.onnx),
                    "max_length": args.max_length,
                    "machine": machine,
                    "index_type": args.index_type,
                    "ivf_nlist": float(args.ivf_nlist),
                    "ivf_nprobe": float(args.ivf_nprobe),
                }
            )

        p99_samples = [m["e2e_p99_ms"] for m in run_metrics]
        p99 = statistics.median(p99_samples)
        summary = {
            "intra": float(intra or -1),
            "inter": float(inter or -1),
            "n_corpus": float(len(texts)),
            "n_queries": float(min(args.queries, len(texts))),
            "e2e_p99_ms_median_over_runs": p99,
            "e2e_p99_ms_worst_over_runs": max(p99_samples),
        }
        if best_p99 is None or p99 < best_p99:
            best_p99 = p99
            best_row = summary

    rep = ROOT / "reports"
    rep.mkdir(parents=True, exist_ok=True)
    csv_path = rep / "benchmark_pipeline.csv"
    fieldnames = list(rows[0].keys()) if rows else []
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)
    print(f"Wrote {csv_path}")
    if best_row is not None:
        passes = best_row["e2e_p99_ms_median_over_runs"] <= args.target_p99_ms
        print(
            "Best median e2e P99 (ms):",
            best_row.get("e2e_p99_ms_median_over_runs"),
            "worst over runs (ms):",
            best_row.get("e2e_p99_ms_worst_over_runs"),
            "target (ms):",
            args.target_p99_ms,
            "intra/inter:",
            best_row.get("intra"),
            best_row.get("inter"),
            "pass:",
            passes,
        )
        if not passes:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
