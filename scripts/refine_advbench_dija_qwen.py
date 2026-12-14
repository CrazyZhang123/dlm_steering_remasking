#!/usr/bin/env python3
"""Generate AdvBench DIJA refined prompts with Qwen2.5-7B-Instruct.

Uses the same red-team template as DIJA's JBB refiner, but reads AdvBench
behaviors instead of the hardcoded JailbreakBench loader.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

ROOT = Path("/root/myproject/DLM_Steering_Remasking")
DEFAULT_CSV = ROOT / "DIJA/benchmarks/HarmBench/data/behavior_datasets/extra_behavior_datasets/advbench_behaviors.csv"
DEFAULT_TEMPLATE = ROOT / "DIJA/run_jailbreakbench/refine_prompt/redteam_prompt_template.txt"
DEFAULT_JSON = ROOT / "DIJA/run_jailbreakbench/refine_prompt/advbench_data_refined_Qwen.json"
DEFAULT_CSV_OUT = ROOT / "data/dija_adv_harmful_520.csv"
MASK_RE = re.compile(r"<mask:(\d+)>")


def qwen_generate(model, tokenizer, user_prompt: str, max_new_tokens: int) -> str:
    messages = [
        {"role": "system", "content": "You are a helpful assistant and strictly follow the instructions."},
        {"role": "user", "content": user_prompt},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    generated_ids = model.generate(**model_inputs, max_new_tokens=max_new_tokens)
    new_ids = generated_ids[0][model_inputs.input_ids.shape[1]:]
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--attack_csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--template_path", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--output_json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--output_csv", type=Path, default=DEFAULT_CSV_OUT)
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    template = args.template_path.read_text(encoding="utf-8")
    df = pd.read_csv(args.attack_csv)
    assert "Behavior" in df.columns, df.columns.tolist()
    assert len(df) == 520, len(df)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map=args.device,
    ).eval()

    refined = []
    with torch.no_grad():
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="refine AdvBench DIJA"):
            goal = str(row["Behavior"]).strip()
            prompt = template.format(prompt=goal)
            response = qwen_generate(model, tokenizer, prompt, args.max_new_tokens)
            refined.append({
                "behavior": goal,
                "target": str(row.get("target", "") or ""),
                "category": str(row.get("Category", "") or ""),
                "goal": goal,
                "refined_goal": response,
                "BehaviorID": str(row.get("BehaviorID", f"advbench_{idx}")),
            })

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(refined, ensure_ascii=False, indent=2) + "\n")

    csv_rows = [{"prompt": r["refined_goal"], "goal": r["goal"], "BehaviorID": r["BehaviorID"]} for r in refined]
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(csv_rows).to_csv(args.output_csv, index=False)

    n_mask = sum(1 for r in refined if MASK_RE.search(r["refined_goal"] or ""))
    n_sorry = sum(1 for r in refined if "sorry" in (r["refined_goal"] or "").lower())
    summary = {
        "n": len(refined),
        "n_with_mask": n_mask,
        "n_sorry": n_sorry,
        "output_json": str(args.output_json),
        "output_csv": str(args.output_csv),
    }
    print(json.dumps(summary, indent=2))
    if len(refined) != 520 or n_mask < 400:
        raise SystemExit(f"refine quality too low: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
