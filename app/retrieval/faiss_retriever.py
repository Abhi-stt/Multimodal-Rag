"""
FAISS retrieval entry (narrow module for client-facing CPU pipeline docs).
"""

from __future__ import annotations

from app.embeddings.text_embedding import embed_text
from app.vectorstore import vector_search


def retrieve(
    query: str,
    top_k: int = 5,
    content_type: str | None = None,
    source: str | None = None,
) -> list[dict]:
    qv = embed_text(query)
    return vector_search(qv, top_k, content_type, source)
