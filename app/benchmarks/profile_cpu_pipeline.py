"""
Thin helpers for CPU ONNX + FAISS profiling (imported by scripts/tests).
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import time
from pathlib import Path

import faiss
import numpy as np

from app.embeddings.onnx_embedder import OnnxEmbedder


def build_flat_ip_index(vectors: np.ndarray) -> faiss.Index:
    x = vectors.astype(np.float32).copy()
    faiss.normalize_L2(x)
    index = faiss.IndexFlatIP(x.shape[1])
    index.add(x)
    return index


def time_one_query(
    embedder: OnnxEmbedder,
    index: faiss.Index,
    text: str,
    top_k: int = 5,
) -> dict[str, float]:
    t0 = time.perf_counter()
    v, parts = embedder.encode(text, return_timings=True)  # type: ignore[union-attr]
    t1 = time.perf_counter()
    qv = v.astype(np.float32).copy()
    faiss.normalize_L2(qv)
    index.search(qv, top_k)
    t2 = time.perf_counter()
    return {
        "tokenize_ms": parts["tokenize_s"] * 1000,
        "onnx_ms": parts["onnx_s"] * 1000,
        "pool_norm_ms": parts["pool_norm_s"] * 1000,
        "faiss_ms": (t2 - t1) * 1000,
        "e2e_ms": (t2 - t0) * 1000,
    }


def default_onnx_path(project_root: Path | None = None) -> Path:
    root = project_root or Path(__file__).resolve().parents[2]
    return root / "artifacts" / "models" / "minilm_fp32_onnx" / "model.onnx"
