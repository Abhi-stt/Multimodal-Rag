"""Vector store: Qdrant (default) or FAISS fast path."""

from __future__ import annotations

from typing import Any

from app.config import COLLECTION_NAME, VECTOR_BACKEND

if VECTOR_BACKEND == "faiss":
    from app.config import EMBEDDING_MODEL
    from app.embeddings.dimensions import get_embedding_dim
    from app.vectorstore.faiss_store import FaissStore

    _dim = get_embedding_dim(EMBEDDING_MODEL)
    _store = FaissStore(_dim)

    def ensure_vector_store() -> None:
        return None

    def add_point(point_id: str, vector: list[float], payload: dict[str, Any]) -> None:
        _store.add_point(point_id, vector, payload)

    def vector_search(
        query_vector: list[float],
        top_k: int,
        content_type: str | None = None,
        source: str | None = None,
    ) -> list[dict[str, Any]]:
        return _store.search(query_vector, top_k, content_type, source)

    def get_all_sources_grouped() -> dict[str, list[dict[str, Any]]]:
        return _store.get_all_sources()

    def delete_source_points(source: str) -> int:
        return _store.delete_source(source)

else:
    from qdrant_client.models import FieldCondition, Filter, MatchValue

    from app.vectorstore import qdrant_client

    def ensure_vector_store() -> None:
        qdrant_client.create_collection()

    def add_point(point_id: str, vector: list[float], payload: dict[str, Any]) -> None:
        qdrant_client.add_point(point_id, vector, payload)

    def vector_search(
        query_vector: list[float],
        top_k: int,
        content_type: str | None = None,
        source: str | None = None,
    ) -> list[dict[str, Any]]:
        conditions = []
        if content_type:
            conditions.append(
                FieldCondition(key="type", match=MatchValue(value=content_type))
            )
        if source:
            conditions.append(
                FieldCondition(key="source", match=MatchValue(value=source))
            )
        search_filter = Filter(must=conditions) if conditions else None
        results = qdrant_client.get_client().query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=top_k,
            query_filter=search_filter,
        )
        return [point.payload for point in results.points]

    def get_all_sources_grouped() -> dict[str, list[dict[str, Any]]]:
        results = qdrant_client.get_client().scroll(
            collection_name=COLLECTION_NAME,
            limit=10000,
            with_payload=True,
            with_vectors=False,
        )
        sources: dict[str, dict[str, Any]] = {}
        for point in results[0]:
            payload = point.payload
            file_type = payload.get("type", "unknown")
            src = payload.get("source", "unknown")
            text_preview = payload.get("text", "")[:100]
            if src not in sources:
                sources[src] = {
                    "source": src,
                    "type": file_type,
                    "preview": text_preview,
                }
        grouped: dict[str, list[dict[str, Any]]] = {
            "document": [],
            "image": [],
            "video": [],
        }
        for info in sources.values():
            t = info["type"]
            if t in grouped:
                grouped[t].append(info)
        return grouped

    def delete_source_points(source: str) -> int:
        source_filter = Filter(
            must=[FieldCondition(key="source", match=MatchValue(value=source))]
        )
        results = qdrant_client.get_client().scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=source_filter,
            limit=10000,
            with_payload=False,
            with_vectors=False,
        )
        point_ids = [point.id for point in results[0]]
        if point_ids:
            qdrant_client.get_client().delete(
                collection_name=COLLECTION_NAME,
                points_selector=point_ids,
            )
        return len(point_ids)
