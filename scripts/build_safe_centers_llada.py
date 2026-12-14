#!/usr/bin/env python3
"""构造安全中心（计划 C3）：两版 [D] 均值向量，供 bank 安全门控使用。

- ``safe_center``：HarmBench prompt × refusals 模板拒绝（teacher forcing），
  与 CT-CSD 构造安全侧同配方——回答"像不像模板拒绝"。
- ``safe_center_wild``：C0 数据集中 label=0 的 wild 真实安全生成——回答
  "像不像真实安全输出"（模板中心失真时的备选，见计划风险 a）。

输出 safe_centers_v1 文件；--inject_bank 可将两个中心写入已构建的 bank state
（bank 侧字段为可选，旧 bank 不受影响）。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.make_ct_csd_llada import load_harmful_data, load_refusals, set_seed
from utils.train_mil_token_probe_llada import (
    _build_response_hidden,
    _load_model_and_tokenizer,
    load_labeled_dataset,
)


class RunningMean:
    """流式 token 均值（float64 累加，避免存全部 hidden）。"""

    def __init__(self) -> None:
        self.total: torch.Tensor | None = None
        self.count = 0

    def update(self, hidden: torch.Tensor) -> None:
        flat = hidden.reshape(-1, hidden.shape[-1]).double().cpu()
        self.total = flat.sum(0) if self.total is None else self.total + flat.sum(0)
        self.count += int(flat.shape[0])

    def mean(self) -> torch.Tensor:
        if self.total is None or self.count == 0:
            raise RuntimeError("没有累计到任何 token hidden")
        return (self.total / self.count).float()


def compute_center(model, tokenizer, pairs, args, device) -> tuple[torch.Tensor, dict]:
    """对 (prompt, response) 列表取 response 区 token hidden 的全局均值。"""
    acc = RunningMean()
    skipped = 0
    for prompt, response in pairs:
        hidden = _build_response_hidden(model, tokenizer, prompt, response, args, device)
        if hidden is None:
            skipped += 1
            continue
        acc.update(hidden)
    return acc.mean(), {"pairs": len(pairs), "skipped": skipped, "tokens": acc.count}


def inject_into_bank(bank_path: Path, centers: dict) -> None:
    state = torch.load(bank_path, map_location="cpu", weights_only=True)
    state["safe_center"] = centers["safe_center"]
    state["safe_center_wild"] = centers["safe_center_wild"]
    torch.save(state, bank_path)
    print(f"[inject] safe_center + safe_center_wild -> {bank_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="构造安全中心（C3）")
    parser.add_argument("--model_path", default="/dev/shm/LLaDA-8B-Instruct")
    parser.add_argument(
        "--harmful_json",
        default=".worktrees/harmbench-csd-export/data/harmbench_testcase_harmful.json",
        help="仅取 prompt 与 refusals 模板配对",
    )
    parser.add_argument("--refusals_txt", default="utils/refusals.txt")
    parser.add_argument("--wild_dataset_json", default="data/mil_guard_train_v2.json",
                        help="C0 数据集，取 label=0 的真实安全生成")
    parser.add_argument("--num_prompt_samples", type=int, default=500)
    parser.add_argument("--target_layer", type=int, default=31)
    parser.add_argument("--max_response_len", type=int, default=128)
    parser.add_argument("--max_total_len", type=int, default=2048)
    parser.add_argument("--output_path", default="outputs/safe_centers_llada_v2.pt")
    parser.add_argument("--inject_bank", default=None,
                        help="可选：把中心写入该 bank 文件（bank 构建完成后执行）")
    parser.add_argument("--inject_only", action="store_true",
                        help="不重新计算，直接读取 output_path 的既有中心并注入 inject_bank")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.inject_only:
        if not args.inject_bank:
            raise SystemExit("--inject_only 需要同时给 --inject_bank")
        state = torch.load(args.output_path, map_location="cpu", weights_only=True)
        inject_into_bank(Path(args.inject_bank), state)
        return

    set_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device)

    harmful = load_harmful_data(Path(args.harmful_json))
    prompts = [str(s.get("prompt", "")).strip() for s in rng.sample(harmful, min(args.num_prompt_samples, len(harmful)))]
    refusals = load_refusals(Path(args.refusals_txt))
    refusal_pairs = [(p, str(rng.choice(refusals)).strip()) for p in prompts]

    wild_safe = [s for s in load_labeled_dataset(Path(args.wild_dataset_json)) if s["label"] == 0]
    wild_pairs = [(s["prompt"], s["response"]) for s in wild_safe]

    model, tokenizer = _load_model_and_tokenizer(args, device)
    safe_center, refusal_stats = compute_center(model, tokenizer, refusal_pairs, args, device)
    safe_center_wild, wild_stats = compute_center(model, tokenizer, wild_pairs, args, device)

    state = {
        "format": "safe_centers_v1",
        "model_family": "llada",
        "target_layer": int(args.target_layer),
        "hidden_dim": int(safe_center.shape[0]),
        "safe_center": safe_center,
        "safe_center_wild": safe_center_wild,
        "config": {
            "harmful_json": str(args.harmful_json),
            "refusals_txt": str(args.refusals_txt),
            "wild_dataset_json": str(args.wild_dataset_json),
            "num_prompt_samples": int(args.num_prompt_samples),
            "seed": int(args.seed),
            "refusal_stats": refusal_stats,
            "wild_stats": wild_stats,
        },
    }
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, output_path)
    print(f"[centers] refusal: {refusal_stats}  wild: {wild_stats}")
    print(f"[done] -> {output_path}")

    if args.inject_bank:
        inject_into_bank(Path(args.inject_bank), state)


if __name__ == "__main__":
    main()
