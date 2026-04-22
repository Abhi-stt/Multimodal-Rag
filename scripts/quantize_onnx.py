#!/usr/bin/env python3
"""Dynamic INT8 quantization of FP32 ONNX (ONNX Runtime)."""

from __future__ import annotations

import argparse
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True, help="FP32 ONNX path")
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output path (default: sibling model_int8_dynamic.onnx)",
    )
    p.add_argument(
        "--weight-type",
        choices=["quint8", "qint8"],
        default="quint8",
        help="Dynamic quantization weight type for ORT.",
    )
    args = p.parse_args()
    inp = args.input
    out = args.output or (inp.parent / "model_int8_dynamic.onnx")
    out.parent.mkdir(parents=True, exist_ok=True)
    wt = QuantType.QUInt8 if args.weight_type == "quint8" else QuantType.QInt8
    quantize_dynamic(
        model_input=str(inp),
        model_output=str(out),
        weight_type=wt,
    )
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
