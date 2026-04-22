#!/usr/bin/env python3
"""
Export embedding backbone to FP32 ONNX (last_hidden_state).
Uses Hugging Face Optimum (avoids brittle TorchScript tracing on newer Transformers).
Mean pooling + L2 norm stay in app/embeddings/onnx_embedder.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _mean_pool_np(last_hidden: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
    mask = attention_mask.astype(np.float32)
    mask_exp = np.expand_dims(mask, -1)
    summed = (last_hidden * mask_exp).sum(axis=1)
    denom = np.clip(mask.sum(axis=1, keepdims=True), 1e-9, None)
    return summed / denom


def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(n, 1e-12, None)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="HF model id (same as EMBEDDING_MODEL)",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=ROOT / "artifacts" / "models" / "minilm_fp32_onnx",
        help="Output directory (contains model.onnx)",
    )
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    out_path = args.outdir / "model.onnx"

    try:
        from optimum.onnxruntime import ORTModelForFeatureExtraction
    except ImportError as e:
        raise SystemExit(
            "Install Optimum with ONNX extras: pip install 'optimum[onnxruntime]'"
        ) from e

    ort_model = ORTModelForFeatureExtraction.from_pretrained(
        args.model,
        export=True,
    )
    ort_model.save_pretrained(str(args.outdir))
    if not out_path.is_file():
        # Some versions name differently; pick first onnx
        onxs = list(args.outdir.glob("*.onnx"))
        if not onxs:
            raise SystemExit("Export finished but no .onnx file found in outdir")
        out_path = onxs[0]
    print(f"Wrote {out_path}")

    # Verify ORT runs
    import onnxruntime as ort

    tok = AutoTokenizer.from_pretrained(args.model)
    texts = ["short query", "a slightly longer piece of text for export verification"]
    enc = tok(texts, padding=True, truncation=True, max_length=32, return_tensors="np")
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    feed = {
        "input_ids": enc["input_ids"].astype(np.int64),
        "attention_mask": enc["attention_mask"].astype(np.int64),
    }
    names = {i.name for i in sess.get_inputs()}
    if "token_type_ids" in names:
        if "token_type_ids" in enc:
            feed["token_type_ids"] = enc["token_type_ids"].astype(np.int64)
        else:
            feed["token_type_ids"] = np.zeros_like(feed["input_ids"])
    ort_out = sess.run(None, feed)[0]

    with torch.no_grad():
        from transformers import AutoModel

        m = AutoModel.from_pretrained(args.model)
        pt_ids = torch.from_numpy(enc["input_ids"])
        pt_mask = torch.from_numpy(enc["attention_mask"])
        pt_out = m(input_ids=pt_ids, attention_mask=pt_mask).last_hidden_state.numpy()
    err = np.abs(pt_out - ort_out).max()
    print(f"max abs diff ORT vs torch last_hidden_state: {err:.6e}")

    try:
        from sentence_transformers import SentenceTransformer

        st = SentenceTransformer(args.model)
        st_vec = st.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        pooled = _l2(_mean_pool_np(ort_out, enc["attention_mask"]))
        sim = np.diag(
            np.matmul(st_vec, pooled.T)
            / (np.linalg.norm(st_vec, axis=1) * np.linalg.norm(pooled, axis=1) + 1e-12)
        )
        print(f"diagonal cosine ST vs ORT+pool (sample): {sim}")
    except Exception as e:
        print("(optional ST compare skipped)", e)


if __name__ == "__main__":
    main()
