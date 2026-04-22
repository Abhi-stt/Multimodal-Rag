from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

from app.config import COLLECTION_NAME, EMBEDDING_MODEL, QDRANT_PATH
from app.embeddings.dimensions import get_embedding_dim

_client: QdrantClient | None = None


def get_client() -> QdrantClient:
    """Lazy client so importing the package does not grab the on-disk lock."""
    global _client
    if _client is None:
        _client = QdrantClient(path=QDRANT_PATH)
    return _client


def create_collection():
    """Create the Qdrant collection if it does not already exist."""
    client = get_client()
    collections = client.get_collections().collections
    existing = [c.name for c in collections]

    if COLLECTION_NAME not in existing:
        dim = get_embedding_dim(EMBEDDING_MODEL)
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=dim,
                distance=Distance.COSINE,
            ),
        )


def add_point(id: str, vector: list, payload: dict):
    """Upsert a single point into the collection."""
    client = get_client()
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
