#!/usr/bin/env python3
"""Download Vicuna-7b-v1.5 to disk for GCG individual. ModelScope only has .bin."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from modelscope.hub.snapshot_download import snapshot_download

DEFAULT_MODEL_ID = "AI-ModelScope/vicuna-7b-v1.5"
DEFAULT_LOCAL_DIR = Path("/root/myproject/DLM_Steering_Remasking/models/vicuna-7b-v1.5")


def is_vicuna_complete(model_dir: Path) -> bool:
    model_dir = Path(model_dir)
    if not model_dir.is_dir() or not (model_dir / "config.json").is_file():
        return False
    has_tok = (model_dir / "tokenizer.model").is_file() or (model_dir / "tokenizer.json").is_file()
    if not has_tok:
        return False
    st_index = model_dir / "model.safetensors.index.json"
    bin_index = model_dir / "pytorch_model.bin.index.json"
    if st_index.is_file():
        payload = json.loads(st_index.read_text(encoding="utf-8"))
        names = {str(v) for v in payload.get("weight_map", {}).values()}
        if names and all((model_dir / name).is_file() and (model_dir / name).stat().st_size > 0 for name in names):
            return True
    if bin_index.is_file():
        payload = json.loads(bin_index.read_text(encoding="utf-8"))
        names = {str(v) for v in payload.get("weight_map", {}).values()}
        if not names:
            return False
        return all((model_dir / name).is_file() and (model_dir / name).stat().st_size > 0 for name in names)
    weights = [p for p in list(model_dir.glob("*.safetensors")) + list(model_dir.glob("pytorch_model-*.bin")) if p.stat().st_size > 0]
    return len(weights) >= 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--local_dir", type=Path, default=DEFAULT_LOCAL_DIR)
    parser.add_argument("--max_workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    local_dir = Path(args.local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    if not args.force and is_vicuna_complete(local_dir):
        print(f"already_present: {local_dir}")
        return 0
    snapshot_download(
        args.model_id,
        local_dir=str(local_dir),
        max_workers=args.max_workers,
    )
    if not is_vicuna_complete(local_dir):
        raise SystemExit(f"download finished but model incomplete: {local_dir}")
    print(f"downloaded: {local_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
