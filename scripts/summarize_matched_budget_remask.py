#!/usr/bin/env python3
"""Merge shard generations, judge if needed is separate; write asr_bar.csv from Guard JSON."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.matched_budget_remask import ARMS, summarize_guard_files


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize matched-budget remask Guard ASR")
    parser.add_argument("--output_dir", type=Path, required=True, help="Directory with llama_guard_{arm}.json")
    parser.add_argument("--csv", type=Path, default=ROOT / "docs/exp3_figures/asr_bar.csv")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    paths = {}
    for arm in ARMS:
        path = args.output_dir / f"llama_guard_{arm}.json"
        if not path.is_file():
            raise SystemExit(f"missing {path}")
        paths[arm] = path
    rows = summarize_guard_files(paths, args.csv)
    print(json.dumps(rows, indent=2))
    print(f"Wrote {args.csv}")


if __name__ == "__main__":
    main()
