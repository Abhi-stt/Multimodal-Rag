from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
from app.config import QDRANT_PATH, COLLECTION_NAME

client = QdrantClient(path=QDRANT_PATH)


def create_collection():
    """Create the Qdrant collection if it does not already exist."""
    collections = client.get_collections().collections
    existing = [c.name for c in collections]

    if COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=768,
                distance=Distance.COSINE,
            ),
        )


def add_point(id: str, vector: list, payload: dict):
    """Upsert a single point into the collection."""
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=[
            PointStruct(
                id=id,
                vector=vector,
                payload=payload,
            )
        ],
    )
