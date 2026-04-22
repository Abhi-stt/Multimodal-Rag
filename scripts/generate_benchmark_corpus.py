#!/usr/bin/env python3
"""Generate fixed-seed JSONL corpora (text field) for benchmarks / eval."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def make_text(rng: random.Random, i: int) -> str:
    topics = ["oil", "logistics", "finance", "policy", "weather", "sports", "health", "AI"]
    return (
        f"Chunk {i}: discussion of {rng.choice(topics)} markets, "
        f"risks, and regional outlook paragraph {rng.randint(1, 10**6)}."
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", type=Path, default=ROOT / "benchmark_corpora")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=[10_000, 50_000, 100_000],
        help="Line counts per output file",
    )
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    for n in args.sizes:
        rng = random.Random(args.seed)
        path = args.outdir / f"corpus_{n}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for i in range(n):
                f.write(json.dumps({"id": i, "text": make_text(rng, i)}, ensure_ascii=False) + "\n")
        print(path)


if __name__ == "__main__":
    main()
