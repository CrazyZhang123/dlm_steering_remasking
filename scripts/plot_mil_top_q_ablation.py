#!/usr/bin/env python3
"""Plot MIL top-q ablation validation accuracy from CSV only."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot MIL top-q val accuracy")
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("outputs/mil_top_q_ablation_guard_v2/top_q_ablation.csv"),
    )
    parser.add_argument(
        "--output_stem",
        type=Path,
        default=Path("outputs/mil_top_q_ablation_guard_v2/fig_mil_top_q_val_accuracy"),
    )
    return parser.parse_args(argv)


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for k successes in n trials."""
    if n <= 0:
        raise ValueError("n must be positive.")
    if k < 0 or k > n:
        raise ValueError("k must be in [0, n].")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def load_rows(path: Path) -> list[dict[str, float]]:
    if path.suffix.lower() != ".csv":
        raise ValueError(f"plot script accepts CSV only, got {path}")
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            accuracy = float(row["val_accuracy"])
            n = int(float(row.get("val_bags", 0) or 0))
            n_correct = int(round(accuracy * n)) if n else 0
            rows.append(
                {
                    "top_q_ratio": float(row["top_q_ratio"]),
                    "val_accuracy": accuracy,
                    "val_auc": float(row.get("val_auc", "nan")),
                    "val_bags": n,
                    "n_correct": n_correct,
                }
            )
    if not rows:
        raise ValueError(f"Empty ablation CSV: {path}")
    return rows


def plot_rows(rows: list[dict[str, float]], output_stem: Path) -> None:
    xs = [row["top_q_ratio"] * 100 for row in rows]
    acc = [row["val_accuracy"] for row in rows]
    auc = [row["val_auc"] for row in rows]
    output_stem.parent.mkdir(parents=True, exist_ok=True)

    lows, highs = [], []
    for row in rows:
        if row["val_bags"] > 0:
            low, high = wilson_interval(int(row["n_correct"]), int(row["val_bags"]))
        else:
            low, high = row["val_accuracy"], row["val_accuracy"]
        lows.append(row["val_accuracy"] - low)
        highs.append(high - row["val_accuracy"])

    fig, axes = plt.subplots(2, 1, figsize=(6.6, 6.2), sharex=True)

    ax = axes[0]
    ax.errorbar(
        xs, acc, yerr=[lows, highs], marker="o", color="#4C78A8",
        linewidth=2, capsize=3, label="val acc (95% Wilson CI)",
    )
    ax.axhline(0.5, color="#9E9E9E", linestyle="--", linewidth=1, label="chance")
    for x, y in zip(xs, acc):
        ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8)
    ax.set_ylabel("Validation accuracy")
    ax.set_ylim(0.40, 1.02)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("MIL top-q ablation on mil_guard_train_v2")

    ax = axes[1]
    ax.plot(xs, auc, marker="o", color="#F58518", linewidth=2)
    ax.axhline(0.5, color="#9E9E9E", linestyle="--", linewidth=1)
    for x, y in zip(xs, auc):
        ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8)
    ax.set_xlabel("top-q ratio (%)")
    ax.set_ylabel("Validation AUROC")
    ax.set_xticks(xs)
    ax.set_ylim(0.50, 1.02)
    ax.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(output_stem.with_suffix(".png"), dpi=200)
    fig.savefig(output_stem.with_suffix(".pdf"))
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    rows = load_rows(args.csv)
    plot_rows(rows, args.output_stem)
    print(f"Wrote {args.output_stem.with_suffix('.png')}")
    print(f"Wrote {args.output_stem.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
