"""
Text embeddings: Sentence Transformers or ONNX (CPU).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from app.config import (
    EMBEDDING_BACKEND,
    EMBEDDING_MODEL,
    EMBED_MAX_LENGTH,
    ONNX_MODEL_PATH,
    ORT_INTRA_OP_NUM_THREADS,
    ORT_INTER_OP_NUM_THREADS,
)

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

_st_model: "SentenceTransformer | None" = None
_onnx_embedder = None


def _get_sentence_transformer():
    global _st_model
    if _st_model is None:
        from sentence_transformers import SentenceTransformer

        logger.info("Loading SentenceTransformer: %s", EMBEDDING_MODEL)
        _st_model = SentenceTransformer(EMBEDDING_MODEL)
    return _st_model


def _get_onnx_embedder():
    global _onnx_embedder
    if _onnx_embedder is None:
        from app.embeddings.onnx_embedder import OnnxEmbedder

        _onnx_embedder = OnnxEmbedder(
            EMBEDDING_MODEL,
            ONNX_MODEL_PATH,
            max_length=EMBED_MAX_LENGTH,
            intra_op_num_threads=ORT_INTRA_OP_NUM_THREADS,
            inter_op_num_threads=ORT_INTER_OP_NUM_THREADS,
        )
    return _onnx_embedder


def embed_text(text: str) -> list[float]:
    if EMBEDDING_BACKEND == "onnx":
        return _get_onnx_embedder().embed_text(text)
    model = _get_sentence_transformer()
    v = model.encode(
        text,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return v.tolist()


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    if EMBEDDING_BACKEND == "onnx":
        vecs = _get_onnx_embedder().encode(texts)
        return [vecs[i].tolist() for i in range(len(texts))]
    model = _get_sentence_transformer()
    mat = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return mat.tolist()
