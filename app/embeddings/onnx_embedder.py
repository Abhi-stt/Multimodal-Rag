"""
CPU ONNX embedding: tokenizer -> ORT -> mean pool -> L2 normalize.
Dependency-light at runtime (transformers + onnxruntime + numpy).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)


def _mean_pool(last_hidden: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
    """last_hidden: [B, T, H], mask: [B, T] -> [B, H]"""
    mask = attention_mask.astype(np.float32)
    mask_exp = np.expand_dims(mask, -1)
    summed = (last_hidden * mask_exp).sum(axis=1)
    denom = np.clip(mask.sum(axis=1, keepdims=True), 1e-9, None)
    return summed / denom


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    return x / norms


class OnnxEmbedder:
    def __init__(
        self,
        model_id: str,
        onnx_path: str | Path,
        max_length: int = 256,
        intra_op_num_threads: int | None = None,
        inter_op_num_threads: int | None = None,
    ):
        self.model_id = model_id
        self.onnx_path = Path(onnx_path)
        self.max_length = max_length
        if not self.onnx_path.is_file():
            raise FileNotFoundError(
                f"ONNX model not found at {self.onnx_path}. Run scripts/export_onnx.py first."
            )
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_op_num_threads is not None:
            so.intra_op_num_threads = int(intra_op_num_threads)
        if inter_op_num_threads is not None:
            so.inter_op_num_threads = int(inter_op_num_threads)
        self._session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {i.name for i in self._session.get_inputs()}

    def _trim_text(self, text: str, max_chars: int = 8000) -> str:
        t = " ".join(text.split())
        if len(t) > max_chars:
            return t[:max_chars]
        return t

    def encode(
        self,
        texts: str | Sequence[str],
        *,
        return_timings: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, float]]:
        import time

        if isinstance(texts, str):
            texts = [texts]
        texts = [self._trim_text(t) for t in texts]

        t0 = time.perf_counter()
        enc = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="np",
        )
        t1 = time.perf_counter()
        feed = {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        }
        if "token_type_ids" in self._input_names:
            if "token_type_ids" in enc:
                feed["token_type_ids"] = enc["token_type_ids"].astype(np.int64)
            else:
                feed["token_type_ids"] = np.zeros_like(feed["input_ids"])

        t2 = time.perf_counter()
        outputs = self._session.run(None, feed)
        t3 = time.perf_counter()
        last_hidden = outputs[0]
        vecs = _mean_pool(last_hidden, enc["attention_mask"])
        vecs = _l2_normalize(vecs.astype(np.float32))
        t4 = time.perf_counter()
        if return_timings:
            timings = {
                "tokenize_s": t1 - t0,
                "onnx_s": t3 - t2,
                "pool_norm_s": t4 - t3,
            }
            return vecs, timings
        return vecs

    def embed_text(self, text: str) -> list[float]:
        v = self.encode(text)
        return v[0].tolist()
