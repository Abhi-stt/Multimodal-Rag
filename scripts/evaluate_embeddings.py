#!/usr/bin/env python3
"""
Compare FP32 vs INT8 ONNX embeddings with quality and latency gates.
Writes reports/eval_embeddings.csv (and prints summary).
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.embeddings.onnx_embedder import OnnxEmbedder  # noqa: E402


def topk_overlap(a_order: list[int], b_order: list[int], k: int) -> float:
    sa = set(a_order[:k])
    sb = set(b_order[:k])
    return len(sa & sb) / float(k) if k else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--fp32", type=Path, required=True)
    ap.add_argument("--int8", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, default=ROOT / "benchmark_corpora" / "small.jsonl")
    ap.add_argument("--queries", type=int, default=20)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument(
        "--max-drift",
        type=float,
        default=0.03,
        help="Fail if mean (1 - cosine) exceeds this threshold.",
    )
    ap.add_argument(
        "--min-overlap",
        type=float,
        default=0.85,
        help="Fail if mean top-k overlap falls below this threshold.",
    )
    ap.add_argument(
        "--require-int8-faster",
        action="store_true",
        help="Fail if INT8 end-to-end encode is slower than FP32.",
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
            f"synthetic benchmark sentence number {i} about oil markets and supply chains"
            for i in range(200)
        ]

    e32 = OnnxEmbedder(args.model, args.fp32, max_length=args.max_length)
    e8 = OnnxEmbedder(args.model, args.int8, max_length=args.max_length)

    t0 = time.perf_counter()
    v32 = e32.encode(texts)
    t_fp32 = time.perf_counter() - t0
    t1 = time.perf_counter()
    v8 = e8.encode(texts)
    t_int8 = time.perf_counter() - t1

    cos = np.sum(v32 * v8, axis=1) / (
        np.linalg.norm(v32, axis=1) * np.linalg.norm(v8, axis=1) + 1e-12
    )
    drift = float(np.mean(1.0 - cos))

    # retrieval overlap on corpus itself (each row as query vs rest)
    corpus = v32
    qn = min(args.queries, len(texts))
    effective_top_k = min(args.top_k, len(texts))
    if effective_top_k <= 0:
        raise SystemExit("No texts available for retrieval overlap evaluation.")
    overlaps = []
    for i in range(qn):
        q = v32[i : i + 1]
        sims32 = (corpus @ q.T).ravel()
        sims8 = (v8 @ v8[i : i + 1].T).ravel()
        order32 = np.argsort(-sims32)[:effective_top_k].tolist()
        order8 = np.argsort(-sims8)[:effective_top_k].tolist()
        overlaps.append(topk_overlap(order32, order8, effective_top_k))
    mean_overlap = float(np.mean(overlaps)) if overlaps else 0.0

    rep = ROOT / "reports"
    rep.mkdir(parents=True, exist_ok=True)
    csv_path = rep / "eval_embeddings.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "model",
                "fp32_path",
                "int8_path",
                "mean_embedding_drift_1_minus_cos",
                "mean_topk_overlap",
                "top_k",
                "fp32_encode_wall_s",
                "int8_encode_wall_s",
                "int8_speedup_vs_fp32_x",
                "quality_pass",
                "latency_pass",
                "overall_pass",
                "n_texts",
            ]
        )
        speedup = t_fp32 / max(t_int8, 1e-12)
        quality_pass = drift <= args.max_drift and mean_overlap >= args.min_overlap
        latency_pass = (not args.require_int8_faster) or (t_int8 <= t_fp32)
        overall_pass = quality_pass and latency_pass
        w.writerow(
            [
                args.model,
                str(args.fp32),
                str(args.int8),
                f"{drift:.6f}",
                f"{mean_overlap:.4f}",
                effective_top_k,
                f"{t_fp32:.4f}",
                f"{t_int8:.4f}",
                f"{speedup:.4f}",
                int(quality_pass),
                int(latency_pass),
                int(overall_pass),
                len(texts),
            ]
        )
    print(f"Wrote {csv_path}")
    print(
        "mean 1-cos:",
        drift,
        "top-k overlap:",
        mean_overlap,
        "fp32 wall s:",
        t_fp32,
        "int8 wall s:",
        t_int8,
        "speedup x:",
        speedup,
        "overall pass:",
        overall_pass,
    )
    if not overall_pass:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
