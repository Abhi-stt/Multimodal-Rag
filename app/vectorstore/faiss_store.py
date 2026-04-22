"""
FAISS + SQLite metadata: CPU semantic search with pluggable index types.
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import logging
import sqlite3
import threading
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from app.config import (
    FAISS_EXPECTED_CHUNKS,
    FAISS_HNSW_EF_CONSTRUCTION,
    FAISS_HNSW_M,
    FAISS_INDEX_FILE,
    FAISS_INDEX_TYPE,
    FAISS_SQLITE_PATH,
)

logger = logging.getLogger(__name__)

_lock = threading.Lock()


def _build_inner_index(dim: int, index_kind: str) -> faiss.Index:
    kind = index_kind.lower()
    if kind == "flat":
        return faiss.IndexFlatIP(dim)
    if kind == "hnsw":
        idx = faiss.IndexHNSWFlat(dim, FAISS_HNSW_M, faiss.METRIC_INNER_PRODUCT)
        idx.hnsw.efConstruction = FAISS_HNSW_EF_CONSTRUCTION
        return idx
    if kind == "ivf":
        raise RuntimeError(
            "FAISS_INDEX_TYPE=ivf requires offline training and is not enabled in the "
            "incremental ingest path. Use flat or hnsw, or add a dedicated training script."
        )
    raise ValueError(f"Unknown FAISS index kind: {index_kind}")


def choose_index_kind_for_new_store(expected_chunks: int, explicit: str) -> str:
    if explicit not in ("auto", "flat", "hnsw", "ivf"):
        explicit = "auto"
    if explicit == "ivf":
        return "ivf"
    if explicit != "auto":
        return explicit
    n = expected_chunks or 0
    if n < 50_000:
        return "flat"
    # 50k–500k and above: HNSW avoids IVF training while staying fast on CPU
    return "hnsw"


class FaissStore:
    def __init__(self, dim: int):
        self.dim = dim
        self.index_path = Path(FAISS_INDEX_FILE)
        self.db_path = Path(FAISS_SQLITE_PATH)
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._ensure_schema()
        self._index: faiss.Index | None = None
        self._index_kind = "flat"
        self._load_or_create()

    def _ensure_schema(self) -> None:
        self._conn.execute(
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
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source)"
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def _get_meta(self, key: str, default: str | None = None) -> str | None:
        row = self._conn.execute(
            "SELECT value FROM meta WHERE key = ?", (key,)
        ).fetchone()
        return row[0] if row else default

    def _set_meta(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )
        self._conn.commit()

    def _load_or_create(self) -> None:
        if self.index_path.is_file():
            self._index = faiss.read_index(str(self.index_path))
            self._index_kind = self._get_meta("index_kind", "flat") or "flat"
            logger.info(
                "Loaded FAISS index (%s) ntotal=%s dim=%s",
                self._index_kind,
                self._index.ntotal,
                self.dim,
            )
            return

        kind = choose_index_kind_for_new_store(FAISS_EXPECTED_CHUNKS, FAISS_INDEX_TYPE)
        if kind == "ivf":
            raise RuntimeError("IVF is not supported for automatic index creation.")
        inner = _build_inner_index(self.dim, kind)
        self._index = faiss.IndexIDMap2(inner)
        self._index_kind = kind
        self._set_meta("index_kind", kind)
        faiss.write_index(self._index, str(self.index_path))
        logger.info("Created new FAISS index kind=%s dim=%s", kind, self.dim)

    def _persist_index(self) -> None:
        if self._index is not None:
            faiss.write_index(self._index, str(self.index_path))

    def _next_id(self) -> int:
        row = self._conn.execute("SELECT MAX(id) FROM chunks").fetchone()[0]
        return int(row) + 1 if row is not None else 0

    def _inner(self) -> faiss.Index:
        return faiss.downcast_index(self._index.index)

    def add_point(self, point_id: str, vector: list[float], payload: dict[str, Any]) -> None:
        _ = point_id
        vec = np.array([vector], dtype=np.float32)
        faiss.normalize_L2(vec)
        with _lock:
            new_id = self._next_id()
            self._index.add_with_ids(vec, np.array([new_id], dtype=np.int64))
            self._conn.execute(
                "INSERT INTO chunks(id, source, type, text, payload_json) VALUES(?,?,?,?,?)",
                (
                    new_id,
                    payload.get("source", ""),
                    payload.get("type", "document"),
                    payload.get("text", ""),
                    json.dumps(payload, ensure_ascii=False),
                ),
            )
            self._conn.commit()
            self._persist_index()

    def search(
        self,
        query_vector: list[float],
        top_k: int,
        content_type: str | None = None,
        source: str | None = None,
    ) -> list[dict[str, Any]]:
        q = np.array([query_vector], dtype=np.float32)
        faiss.normalize_L2(q)
        inner = self._inner()
        if isinstance(inner, faiss.IndexHNSWFlat):
            inner.hnsw.efSearch = 64
        _, ids = self._index.search(q, min(top_k * 20, max(100, top_k)))
        ids_list = [int(i) for i in ids[0] if i != -1]
        if not ids_list:
            return []
        placeholders = ",".join("?" * len(ids_list))
        rows = self._conn.execute(
            f"SELECT id, payload_json FROM chunks WHERE id IN ({placeholders})",
            ids_list,
        ).fetchall()
        by_id = {int(r["id"]): json.loads(r["payload_json"]) for r in rows}
        out: list[dict[str, Any]] = []
        for idx in ids[0]:
            if idx == -1:
                continue
            pl = by_id.get(int(idx))
            if not pl:
                continue
            if content_type and pl.get("type") != content_type:
                continue
            if source and pl.get("source") != source:
                continue
            out.append(pl)
            if len(out) >= top_k:
                break
        return out

    def get_all_sources(self) -> dict[str, list[dict[str, Any]]]:
        rows = self._conn.execute(
            "SELECT source, type, text FROM chunks ORDER BY id"
        ).fetchall()
        seen: dict[str, dict[str, Any]] = {}
        for r in rows:
            src = r["source"]
            if src in seen:
                continue
            seen[src] = {
                "source": src,
                "type": r["type"],
                "preview": (r["text"] or "")[:100],
            }
        grouped: dict[str, list[dict[str, Any]]] = {
            "document": [],
            "image": [],
            "video": [],
        }
        for info in seen.values():
            t = info["type"]
            if t in grouped:
                grouped[t].append(info)
        return grouped

    def delete_source(self, source: str) -> int:
        rows = self._conn.execute(
            "SELECT id FROM chunks WHERE source = ?", (source,)
        ).fetchall()
        ids = np.array([int(r["id"]) for r in rows], dtype=np.int64)
        if ids.size == 0:
            return 0
        with _lock:
            self._index.remove_ids(ids)
            self._conn.execute("DELETE FROM chunks WHERE source = ?", (source,))
            self._conn.commit()
            self._persist_index()
        return int(ids.size)
