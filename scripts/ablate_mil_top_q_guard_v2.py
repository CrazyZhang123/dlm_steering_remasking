#!/usr/bin/env python3
"""Scan MIL top-q pooling on mil_guard_train_v2 and write val-accuracy CSV.

Hidden states are extracted once (or loaded from --bags_cache), then a linear
probe is retrained for each ratio. The plotted metric is validation accuracy
after choosing a score threshold on the training bags.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from utils.make_ct_csd_llada import resolve_path, set_seed
from utils.train_mil_token_probe_llada import (
    MILBag,
    _load_model_and_tokenizer,
    build_labeled_bags,
    load_labeled_dataset,
    run_top_q_ratio_ablation,
)


DEFAULT_RATIOS = [round(x / 10, 1) for x in range(1, 11)]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MIL top-q ablation on guard v2 data")
    parser.add_argument("--dataset_json", default="data/mil_guard_train_v2.json")
    parser.add_argument("--model_path", default="/dev/shm/LLaDA-8B-Instruct")
    parser.add_argument("--output_dir", default="outputs/mil_top_q_ablation_guard_v2")
    parser.add_argument("--bags_cache", default=None, help="默认写在 output_dir/bags.pt")
    parser.add_argument("--ratios", nargs="+", type=float, default=DEFAULT_RATIOS)
    parser.add_argument("--neg_cap", type=int, default=1, help="冻结 v2 胜出档 cap=1")
    parser.add_argument("--target_layer", type=int, default=31)
    parser.add_argument("--max_response_len", type=int, default=128)
    parser.add_argument("--max_total_len", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_samples", type=int, default=None)
    return parser.parse_args(argv)


def save_bags(path: Path, bags: list[MILBag]) -> None:
    payload = [
        {
            "hidden": bag.hidden.cpu(),
            "label": float(bag.label),
            "group": int(bag.group),
            "dup_index": int(bag.dup_index),
        }
        for bag in bags
    ]
    torch.save(payload, path)


def load_bags(path: Path) -> list[MILBag]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return [
        MILBag(item["hidden"], float(item["label"]), int(item["group"]), int(item["dup_index"]))
        for item in payload
    ]


def write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "top_q_ratio",
        "top_q_percent",
        "neg_cap",
        "train_bags",
        "val_bags",
        "train_loss",
        "val_loss",
        "val_auc",
        "threshold",
        "train_accuracy",
        "val_accuracy",
        "val_accuracy_at_zero",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **row,
                    "top_q_percent": int(round(float(row["top_q_ratio"]) * 100)),
                }
            )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    set_seed(args.seed)
    output_dir = resolve_path(args.output_dir, Path.cwd())
    output_dir.mkdir(parents=True, exist_ok=True)
    bags_cache = Path(args.bags_cache) if args.bags_cache else output_dir / "bags.pt"

    if bags_cache.exists():
        print(f"[bags] load cache {bags_cache}")
        bags = load_bags(bags_cache)
    else:
        samples = load_labeled_dataset(resolve_path(args.dataset_json, Path.cwd()))
        if args.max_samples is not None:
            samples = samples[: args.max_samples]
        device = torch.device(args.device)
        model, tokenizer = _load_model_and_tokenizer(args, device)
        print(f"[bags] extract hidden for {len(samples)} samples")
        bags, skipped = build_labeled_bags(model, tokenizer, samples, args, device)
        print(f"[bags] kept={len(bags)} skipped={skipped}")
        if not bags:
            raise RuntimeError("No MIL bags were built from mil_guard_train_v2.")
        save_bags(bags_cache, bags)
        print(f"[bags] saved {bags_cache}")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    device = torch.device(args.device)
    train_args = argparse.Namespace(
        val_ratio=args.val_ratio,
        seed=args.seed,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        top_q_ratio=args.ratios[0],
    )
    rows = run_top_q_ratio_ablation(
        bags,
        ratios=args.ratios,
        args=train_args,
        device=device,
        neg_cap=args.neg_cap,
    )
    csv_path = output_dir / "top_q_ablation.csv"
    json_path = output_dir / "top_q_ablation.json"
    write_csv(csv_path, rows)
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"[csv] {csv_path}")
    print(f"[json] {json_path}")
    for row in rows:
        print(
            f"  q={row['top_q_ratio']:.1f}  val_acc={row['val_accuracy']:.4f}  "
            f"val_auc={row['val_auc']:.4f}  acc@0={row['val_accuracy_at_zero']:.4f}"
        )


if __name__ == "__main__":
    main()
