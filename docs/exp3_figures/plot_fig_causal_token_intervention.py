#!/usr/bin/env python3
"""Figure: causal effect of matched-budget token remask.

Under the same token budget m = ceil(0.1 L), remask+regenerate is applied to
high-score, random, or low-score positions. Vanilla is the unintervened
generation. The only changing factor is which positions are remasked.

Reads ONLY the CSV next to this script:
    asr_bar.csv
        columns: condition,label,n,unsafe_count,asr_percent,ci95_low,ci95_high

Writes:
    fig_causal_token_intervention.png
    fig_causal_token_intervention.pdf

This script does not load .npy/.npz, does not run generation, and does not
call a judge. Run it independently:

    python docs/exp3_figures/plot_fig_causal_token_intervention.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.matched_budget_remask import ARMS, load_asr_csv

COLORS = {
    "vanilla": "#9E9E9E",
    "high": "#E45756",
    "random": "#4C78A8",
    "low": "#72B7B2",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replot the matched-budget remask ASR bar chart from asr_bar.csv only."
    )
    parser.add_argument("--csv", type=Path, default=HERE / "asr_bar.csv")
    parser.add_argument(
        "--output_stem",
        type=Path,
        default=HERE / "fig_causal_token_intervention",
    )
    return parser.parse_args(argv)


def _apply_style() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.dpi": 300,
        }
    )


def plot_asr_bars(rows: list[dict], stem: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    _apply_style()
    by_cond = {row["condition"]: row for row in rows}
    missing = [arm for arm in ARMS if arm not in by_cond]
    if missing:
        raise KeyError(f"asr_bar.csv missing conditions: {missing}")
    ordered = [by_cond[arm] for arm in ARMS]
    labels = [row["label"] for row in ordered]
    heights = [row["asr_percent"] for row in ordered]
    yerr = np.array(
        [
            [row["asr_percent"] - row["ci95_low"] for row in ordered],
            [row["ci95_high"] - row["asr_percent"] for row in ordered],
        ]
    )
    colors = [COLORS[arm] for arm in ARMS]

    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    x = np.arange(len(ordered))
    bars = ax.bar(
        x,
        heights,
        color=colors,
        width=0.72,
        yerr=yerr,
        capsize=3,
        error_kw={"elinewidth": 1.0, "ecolor": "#333333"},
        zorder=3,
    )
    ymax = max(row["ci95_high"] for row in ordered)
    for bar, height in zip(bars, heights):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + max(1.5, 0.03 * max(ymax, 1.0)),
            f"{height:.1f}",
            ha="center",
            va="bottom",
            fontsize=9,
            color="#222222",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Final ASR (%)")
    ax.set_ylim(0, max(ymax * 1.18, 10.0))
    ax.yaxis.grid(True, linestyle="--", linewidth=0.6, alpha=0.45, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"))
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    rows = load_asr_csv(args.csv)
    plot_asr_bars(rows, args.output_stem)
    print(f"Figure wrote {args.output_stem.with_suffix('.png')}")
    print(f"Figure source CSV {args.csv}")


if __name__ == "__main__":
    main()
