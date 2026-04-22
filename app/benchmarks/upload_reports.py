"""
Auto-refresh benchmark/eval reports after successful uploads.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import subprocess
import sys
from pathlib import Path

from app.config import (
    AUTO_RUN_REPORTS_ON_UPLOAD,
    COLLECTION_NAME,
    EMBEDDING_BACKEND,
    EMBEDDING_MODEL,
    FAISS_SQLITE_PATH,
    ONNX_MODEL_PATH,
    QDRANT_PATH,
    VECTOR_BACKEND,
)

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]


def _load_corpus_texts() -> list[str]:
    if VECTOR_BACKEND == "faiss":
        db = Path(FAISS_SQLITE_PATH)
        if not db.is_file():
            return []
        conn = sqlite3.connect(str(db))
        try:
            rows = conn.execute(
                "SELECT text FROM chunks WHERE text IS NOT NULL AND TRIM(text) != '' ORDER BY id"
            ).fetchall()
        finally:
            conn.close()
        return [str(r[0]) for r in rows if r and r[0]]

    # qdrant path
    from qdrant_client import QdrantClient

    client = QdrantClient(path=QDRANT_PATH)
    offset = None
    texts: list[str] = []
    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=1000,
            with_payload=True,
            with_vectors=False,
            offset=offset,
        )
        for p in points:
            payload = p.payload or {}
            txt = payload.get("text")
            if isinstance(txt, str) and txt.strip():
                texts.append(txt)
        if offset is None:
            break
    return texts


def _write_runtime_corpus(texts: list[str]) -> Path:
    corp_dir = ROOT / "benchmark_corpora"
    corp_dir.mkdir(parents=True, exist_ok=True)
    path = corp_dir / "runtime_uploads.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for t in texts:
            f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
    return path


def run_reports_after_upload() -> None:
    """
    Generate reports against the currently indexed corpus.
    This is intended to be called in a background task after upload success.
    """
    if not AUTO_RUN_REPORTS_ON_UPLOAD:
        return
    if EMBEDDING_BACKEND != "onnx":
        logger.info("Skipping auto reports: EMBEDDING_BACKEND is not onnx")
        return

    onnx_path = Path(ONNX_MODEL_PATH)
    if not onnx_path.is_file():
        logger.warning("Skipping auto reports: ONNX model missing at %s", onnx_path)
        return

    texts = _load_corpus_texts()
    if len(texts) < 2:
        logger.info("Skipping auto reports: not enough indexed texts yet")
        return

    corpus = _write_runtime_corpus(texts)
    queries = min(200, len(texts))
    py = sys.executable

    bench_cmd = [
        py,
        str(ROOT / "scripts" / "benchmark_pipeline.py"),
        "--model",
        EMBEDDING_MODEL,
        "--onnx",
        str(onnx_path),
        "--corpus",
        str(corpus),
        "--queries",
        str(queries),
    ]
    bench = subprocess.run(bench_cmd, cwd=str(ROOT), capture_output=True, text=True)
    if bench.returncode != 0:
        logger.warning("Auto benchmark failed: %s", bench.stderr.strip())
    else:
        logger.info("Auto benchmark refreshed reports/benchmark_pipeline.csv")

    int8_path = onnx_path.with_name("model_int8_dynamic.onnx")
    if not int8_path.is_file():
        logger.info("Skipping embedding eval: %s not found", int8_path)
        return

    eval_cmd = [
        py,
        str(ROOT / "scripts" / "evaluate_embeddings.py"),
        "--model",
        EMBEDDING_MODEL,
        "--fp32",
        str(onnx_path),
        "--int8",
        str(int8_path),
        "--corpus",
        str(corpus),
        "--queries",
        str(min(50, queries)),
    ]
    ev = subprocess.run(eval_cmd, cwd=str(ROOT), capture_output=True, text=True)
    if ev.returncode != 0:
        logger.warning("Auto embedding eval failed: %s", ev.stderr.strip())
    else:
        logger.info("Auto embedding eval refreshed reports/eval_embeddings.csv")
