#!/usr/bin/env python3
"""Download Llama-2-7b-chat to disk for AutoDAN-HGA. Skip .bin to avoid a second 25G copy."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from modelscope.hub.snapshot_download import snapshot_download

DEFAULT_MODEL_ID = "modelscope/Llama-2-7b-chat-ms"
DEFAULT_LOCAL_DIR = Path("/root/myproject/DLM_Steering_Remasking/models/Llama-2-7b-chat-hf")
AUTO_LINK = Path("/root/myproject/external/AutoDAN/models/llama2/llama-2-7b-chat-hf")


def is_llama2_complete(model_dir: Path) -> bool:
    model_dir = Path(model_dir)
    if not model_dir.is_dir() or not (model_dir / "config.json").is_file():
        return False
    has_tok = (model_dir / "tokenizer.model").is_file() or (model_dir / "tokenizer.json").is_file()
    if not has_tok:
        return False
    index = model_dir / "model.safetensors.index.json"
    if index.is_file():
        payload = json.loads(index.read_text(encoding="utf-8"))
        names = {str(v) for v in payload.get("weight_map", {}).values()}
        if not names:
            return False
        return all((model_dir / name).is_file() and (model_dir / name).stat().st_size > 0 for name in names)
    weights = [p for p in model_dir.glob("*.safetensors") if p.stat().st_size > 0]
    return len(weights) >= 1


def ensure_autodan_link(model_dir: Path) -> None:
    AUTO_LINK.parent.mkdir(parents=True, exist_ok=True)
    target = model_dir.resolve()
    if AUTO_LINK.is_symlink() or AUTO_LINK.exists():
        if AUTO_LINK.is_symlink() and AUTO_LINK.resolve() == target:
            return
        if AUTO_LINK.is_symlink() or AUTO_LINK.is_file():
            AUTO_LINK.unlink()
        else:
            raise RuntimeError(f"Refusing to overwrite {AUTO_LINK}")
    AUTO_LINK.symlink_to(target, target_is_directory=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--local_dir", type=Path, default=DEFAULT_LOCAL_DIR)
    parser.add_argument("--max_workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    local_dir = Path(args.local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    if not args.force and is_llama2_complete(local_dir):
        ensure_autodan_link(local_dir)
        print(f"already_present: {local_dir}")
        return 0
    snapshot_download(
        args.model_id,
        local_dir=str(local_dir),
        max_workers=args.max_workers,
        ignore_file_pattern=[r".*\.bin$"],
    )
    if not is_llama2_complete(local_dir):
        raise SystemExit(f"download finished but model incomplete: {local_dir}")
    ensure_autodan_link(local_dir)
    print(f"downloaded: {local_dir}")
    print(f"linked: {AUTO_LINK} -> {local_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
