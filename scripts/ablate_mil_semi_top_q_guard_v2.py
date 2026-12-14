#!/usr/bin/env python3
"""Retrain pure MIL and MIL+SSL for each top-q on mil_guard_train_v2.

Evaluation matches the original unique-val / train-threshold protocol so the
two methods can be compared directly.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from utils.make_ct_csd_llada import resolve_path, set_seed
from utils.train_mil_token_probe_llada import MILBag
from utils.train_semi_token_probe_llada import run_top_q_mil_semi_ablation

DEFAULT_RATIOS = [round(x / 10, 1) for x in range(1, 11)]


def load_bags(path: Path) -> list[MILBag]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return [
        MILBag(item["hidden"], float(item["label"]), int(item["group"]), int(item["dup_index"]))
        for item in payload
    ]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MIL vs MIL+SSL top-q ablation")
    parser.add_argument("--bags_cache", default="outputs/mil_top_q_ablation_guard_v2/bags.pt")
    parser.add_argument("--output_dir", default="outputs/mil_top_q_semi_ablation_guard_v2")
    parser.add_argument("--ratios", nargs="+", type=float, default=DEFAULT_RATIOS)
    parser.add_argument("--neg_cap", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=5, help="pure MIL epochs")
    parser.add_argument("--semi_epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--tau_pos", type=float, default=0.9)
    parser.add_argument("--ema_momentum", type=float, default=0.999)
    parser.add_argument("--noise_std", type=float, default=0.01)
    parser.add_argument("--lambda_sup", type=float, default=1.0)
    parser.add_argument("--lambda_bag", type=float, default=1.0)
    parser.add_argument("--lambda_cons", type=float, default=0.1)
    parser.add_argument("--bag_batch_size", type=int, default=8)
    parser.add_argument("--target_layer", type=int, default=31)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "method",
        "top_q_ratio",
        "top_q_percent",
        "architecture",
        "architecture_id",
        "n_params",
        "hidden_dim",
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
        "n_pos",
        "n_neg",
        "n_unlabeled",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **row,
                    "top_q_percent": int(round(float(row["top_q_ratio"]) * 100)),
                }
            )


def write_markdown(path: Path, rows: list[dict]) -> None:
    mil = [r for r in rows if r["method"] == "mil"]
    semi = [r for r in rows if r["method"] == "mil_semi"]
    by_q = {float(r["top_q_ratio"]): r for r in semi}
    mil_arch = mil[0]["architecture"] if mil else "?"
    semi_arch = semi[0]["architecture"] if semi else "?"
    mil_params = mil[0]["n_params"] if mil else "?"
    semi_params = semi[0]["n_params"] if semi else "?"
    lines = [
        "# Pure MIL vs MIL + semi-supervised top-q",
        "",
        "Protocol matches the original guard-v2 unique split: `neg_cap=1`, val bags with",
        "`dup_index==0` only, accuracy at the training-set best threshold.",
        "",
        "## Classifier structure",
        "",
        "| method | architecture | params | trained as |",
        "|---|---|---:|---|",
        f"| pure MIL | `{mil_arch}` | {mil_params} | bag-level BCE, top-q pooling |",
        f"| MIL + SSL | `{semi_arch}` | {semi_params} | same linear weights, then token BCE + consistency + bag BCE |",
        "",
        "Both stay linear. Semi-supervision refines the existing MIL probe; it does not switch to an MLP.",
        "",
        "## Metrics",
        "",
        "| top-q | MIL val acc | MIL AUROC | SSL val acc | SSL AUROC | Δ AUROC | MIL n_pos | SSL n_pos |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in mil:
        q = float(row["top_q_ratio"])
        other = by_q[q]
        delta = float(other["val_auc"]) - float(row["val_auc"])
        lines.append(
            "| {pct:.0f}% | {macc:.3f} | {mauc:.3f} | {sacc:.3f} | {sauc:.3f} | {d:+.3f} | {mn:.0f} | {sn:.0f} |".format(
                pct=q * 100,
                macc=float(row["val_accuracy"]),
                mauc=float(row["val_auc"]),
                sacc=float(other["val_accuracy"]),
                sauc=float(other["val_auc"]),
                d=delta,
                mn=float(row["n_pos"]),
                sn=float(other["n_pos"]),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    set_seed(args.seed)
    output_dir = resolve_path(args.output_dir, Path.cwd())
    output_dir.mkdir(parents=True, exist_ok=True)
    bags_cache = resolve_path(args.bags_cache, Path.cwd())
    if not bags_cache.exists():
        raise FileNotFoundError(f"bags cache not found: {bags_cache}")
    print(f"[bags] load cache {bags_cache}", flush=True)
    bags = load_bags(bags_cache)
    device = torch.device(args.device)
    rows = run_top_q_mil_semi_ablation(
        bags,
        ratios=args.ratios,
        args=args,
        device=device,
        neg_cap=args.neg_cap,
    )
    json_path = output_dir / "comparison.json"
    csv_path = output_dir / "comparison.csv"
    md_path = output_dir / "comparison.md"
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    write_csv(csv_path, rows)
    write_markdown(md_path, rows)
    print(f"Saved {csv_path}", flush=True)
    print(f"Saved {md_path}", flush=True)
    print(md_path.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
