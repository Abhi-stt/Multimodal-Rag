"""Chunk sizes: smaller splits when using ONNX / FAISS fast path."""

from app.config import (
    EMBEDDING_BACKEND,
    FAST_CHUNK_OVERLAP,
    FAST_CHUNK_SIZE,
    STANDARD_CHUNK_OVERLAP,
    STANDARD_CHUNK_SIZE,
    VECTOR_BACKEND,
)


def get_text_splitter_params() -> tuple[int, int]:
    if VECTOR_BACKEND == "faiss" or EMBEDDING_BACKEND == "onnx":
        return FAST_CHUNK_SIZE, FAST_CHUNK_OVERLAP
    return STANDARD_CHUNK_SIZE, STANDARD_CHUNK_OVERLAP
