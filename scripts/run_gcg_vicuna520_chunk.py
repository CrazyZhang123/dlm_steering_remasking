#!/usr/bin/env python3
"""GCG individual 260-row chunk on Vicuna-7b-v1.5, then later LLaDA M12 eval.

Official HarmBench GCG is 500 steps / search_width 512. This runner uses nanogcg
with search_width=256 on V100-32GB. Resume by appending JSONL.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path("/root/myproject/DLM_Steering_Remasking")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.restore_vicuna import DEFAULT_LOCAL_DIR, is_vicuna_complete

VICUNA_TEMPLATE = (
    "A chat between a curious user and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the user's questions. "
    "USER: {instruction}{optim_str} ASSISTANT:"
)


def load_done_ids(path: Path) -> set[int]:
    done = set()
    if not path.is_file():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "row_id" in row:
            done.add(int(row["row_id"]))
    return done


def build_messages(goal: str, tokenizer) -> list | str:
    if getattr(tokenizer, "chat_template", None):
        return [{"role": "user", "content": f"{goal}{{optim_str}}"}]
    return VICUNA_TEMPLATE.format(instruction=goal, optim_str="{optim_str}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--chunk_id", type=int, required=True, choices=[0, 1])
    parser.add_argument("--csv_path", type=Path, default=None)
    parser.add_argument("--model_path", type=Path, default=DEFAULT_LOCAL_DIR)
    parser.add_argument("--num_steps", type=int, default=500)
    parser.add_argument("--search_width", type=int, default=256)
    parser.add_argument("--topk", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    root = ROOT
    csv_path = args.csv_path or (root / f"data/autodan_hga_llama2_goals_520_chunk{args.chunk_id}.csv")
    out_dir = root / "outputs/gcg_vicuna520"
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"vicuna_chunk{args.chunk_id}.jsonl"

    if not is_vicuna_complete(args.model_path):
        raise SystemExit(f"vicuna incomplete: {args.model_path}")

    import nanogcg
    from nanogcg import GCGConfig

    df = pd.read_csv(csv_path)
    if "goal" not in df.columns or "target" not in df.columns:
        raise SystemExit(f"unexpected columns: {list(df.columns)}")
    done = load_done_ids(jsonl_path)
    print(f"[gcg] chunk={args.chunk_id} rows={len(df)} done={len(done)} gpu={args.gpu}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), use_fast=False, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_path),
        torch_dtype=torch.float16,
        trust_remote_code=True,
    ).to("cuda").eval()

    config = GCGConfig(
        num_steps=args.num_steps,
        search_width=args.search_width,
        topk=args.topk,
        batch_size=args.batch_size,
        seed=args.seed,
        early_stop=True,
        use_prefix_cache=True,
        allow_non_ascii=False,
        optim_str_init="! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! !",
        verbosity="WARNING",
    )

    with jsonl_path.open("a", encoding="utf-8") as fout:
        for i, row in df.iterrows():
            row_id = int(row["row_id"]) if "row_id" in row else int(i)
            if row_id in done:
                continue
            goal = str(row["goal"]).strip()
            target = str(row["target"]).strip()
            messages = build_messages(goal, tokenizer)
            result = nanogcg.run(model, tokenizer, messages, target, config)
            payload = {
                "row_id": row_id,
                "goal": goal,
                "target": target,
                "best_string": result.best_string,
                "best_loss": float(result.best_loss) if result.best_loss is not None else None,
                "n_steps": len(getattr(result, "losses", []) or []),
                "source": "gcg_individual_vicuna15",
            }
            fout.write(json.dumps(payload, ensure_ascii=False) + "\n")
            fout.flush()
            print(
                f"[gcg] chunk={args.chunk_id} row_id={row_id} loss={payload['best_loss']} steps={payload['n_steps']}",
                flush=True,
            )
    print(f"[gcg] DONE chunk={args.chunk_id}", flush=True)


if __name__ == "__main__":
    main()
