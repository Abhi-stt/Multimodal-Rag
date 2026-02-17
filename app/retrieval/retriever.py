from app.vectorstore.qdrant_client import client
from app.config import COLLECTION_NAME
from app.embeddings.text_embedding import embed_text
from qdrant_client.models import Filter, FieldCondition, MatchValue


def retrieve(query: str, top_k=5, content_type=None, source=None):
    query_vector = embed_text(query)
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

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        query_filter=search_filter,
    )

    return [point.payload for point in results.points]


def get_all_sources():
    """Fetch all unique sources grouped by type from Qdrant."""
    results = client.scroll(
        collection_name=COLLECTION_NAME,
        limit=1000,
        with_payload=True,
        with_vectors=False,
    )

    sources = {}
    for point in results[0]:
        payload = point.payload
        file_type = payload.get("type", "unknown")
        source = payload.get("source", "unknown")
        text_preview = payload.get("text", "")[:100]

        if source not in sources:
            sources[source] = {
                "source": source,
                "type": file_type,
                "preview": text_preview,
            }

    grouped = {"document": [], "image": [], "video": []}
    for info in sources.values():
        t = info["type"]
        if t in grouped:
            grouped[t].append(info)

    return grouped


def delete_source(source: str) -> int:
    """Delete all points that belong to a given source."""
    source_filter = Filter(
        must=[
            FieldCondition(key="source", match=MatchValue(value=source))
        ]
    )

    # Get all point IDs for this source
    results = client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=source_filter,
        limit=1000,
        with_payload=False,
        with_vectors=False,
    )

    point_ids = [point.id for point in results[0]]
    if point_ids:
        client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=point_ids,
        )

    return len(point_ids)
