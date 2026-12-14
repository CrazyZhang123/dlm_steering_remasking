#!/usr/bin/env python3
"""Restore Qwen2.5-7B-Instruct via ModelScope for DIJA AdvBench refine."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.restore_llada_model import restore_model

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_LOCAL_DIR = Path("/root/myproject/DLM_Steering_Remasking/models/Qwen2.5-7B-Instruct")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--local_dir", type=Path, default=DEFAULT_LOCAL_DIR)
    parser.add_argument("--max_workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    result = restore_model(
        model_id=args.model_id,
        local_dir=args.local_dir,
        max_workers=args.max_workers,
        force=args.force,
    )
    print(f"{result.status}: {result.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
