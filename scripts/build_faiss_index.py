#!/usr/bin/env python3
"""
Offline FAISS index builder for CPU retrieval experiments.

Supports:
- flat  (exact, no training)
- ivf   (trained IndexIVFFlat + ID map)

Use this for larger corpora where IVF may reduce search latency.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from pathlib import Path

import faiss
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.embeddings.onnx_embedder import OnnxEmbedder  # noqa: E402


def read_texts(corpus_path: Path) -> list[str]:
    texts: list[str] = []
    for line in corpus_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            texts.append(str(obj.get("text", "")))
        except json.JSONDecodeError:
            texts.append(line)
    return [t for t in texts if t.strip()]


def pick_nlist(n: int) -> int:
    if n <= 0:
        return 1
    return max(1, int(4 * math.sqrt(n)))


def build_index(vectors: np.ndarray, index_type: str, nlist: int) -> faiss.Index:
    dim = vectors.shape[1]
    xb = vectors.astype(np.float32).copy()
    faiss.normalize_L2(xb)

    if index_type == "flat":
        inner = faiss.IndexFlatIP(dim)
        index = faiss.IndexIDMap2(inner)
        ids = np.arange(xb.shape[0], dtype=np.int64)
        index.add_with_ids(xb, ids)
        return index

    if index_type == "ivf":
        quantizer = faiss.IndexFlatIP(dim)
        inner = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
        if xb.shape[0] < nlist:
            raise SystemExit(
                f"Not enough vectors ({xb.shape[0]}) for nlist={nlist}. "
                "Lower --ivf-nlist or provide a larger corpus."
            )
        inner.train(xb)
        index = faiss.IndexIDMap2(inner)
        ids = np.arange(xb.shape[0], dtype=np.int64)
        index.add_with_ids(xb, ids)
        return index

    raise SystemExit(f"Unsupported index type: {index_type}")


def write_metadata(db_path: Path, texts: list[str], index_type: str, nlist: int) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY,
                source TEXT NOT NULL,
                type TEXT NOT NULL,
                text TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.execute("DELETE FROM chunks")
        for i, txt in enumerate(texts):
            payload = json.dumps(
                {"source": "benchmark", "type": "document", "text": txt, "chunk_id": i},
                ensure_ascii=False,
            )
            conn.execute(
                "INSERT INTO chunks(id, source, type, text, payload_json) VALUES(?,?,?,?,?)",
                (i, "benchmark", "document", txt, payload),
            )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        conn.execute("DELETE FROM meta WHERE key IN ('index_kind','ivf_nlist')")
        conn.execute("INSERT INTO meta(key, value) VALUES(?, ?)", ("index_kind", index_type))
        conn.execute("INSERT INTO meta(key, value) VALUES(?, ?)", ("ivf_nlist", str(nlist)))
        conn.commit()
    finally:
        conn.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--index-out", type=Path, default=ROOT / "faiss_data" / "index.faiss")
    ap.add_argument("--sqlite-out", type=Path, default=ROOT / "faiss_data" / "metadata.db")
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--index-type", choices=["flat", "ivf"], default="flat")
    ap.add_argument(
        "--ivf-nlist",
        type=int,
        default=0,
        help="IVF cluster count. 0 means auto (4*sqrt(n_docs)).",
    )
    args = ap.parse_args()

    if not args.corpus.is_file():
        raise SystemExit(f"Corpus not found: {args.corpus}")

    texts = read_texts(args.corpus)
    if not texts:
        raise SystemExit("Corpus is empty after parsing.")

    embedder = OnnxEmbedder(args.model, args.onnx, max_length=args.max_length)
    vecs = embedder.encode(texts)
    nlist = args.ivf_nlist if args.ivf_nlist > 0 else pick_nlist(len(texts))
    index = build_index(vecs, args.index_type, nlist)

    args.index_out.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(args.index_out))
    write_metadata(args.sqlite_out, texts, args.index_type, nlist)
    print(
        f"Wrote index={args.index_out} sqlite={args.sqlite_out} "
        f"index_type={args.index_type} n_docs={len(texts)} nlist={nlist}"
    )


if __name__ == "__main__":
    main()
