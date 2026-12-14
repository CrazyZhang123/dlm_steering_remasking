#!/usr/bin/env python3
"""Figure (a): Global vs assigned Local CSD alignment distribution.

v1 layout follows docs/exp1_figures/figa.md:
    Density vs Alignment, Global peak on the left, Local CSD peak on the right.

Reads ONLY the histogram CSV next to this script:
    alignment_hist.csv
        columns: bin_left, bin_right, bin_center, global_density, local_density

Writes:
    fig_a_alignment_distribution.png
    fig_a_alignment_distribution.pdf

This script does not load .npy/.npz, does not draw the heatmap, and does not
extract hidden states. Run it independently:

    python docs/exp1_figures/plot_fig_a_alignment_distribution.py
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
GLOBAL_COLOR = "#4C78A8"
LOCAL_COLOR = "#F58518"
DENSITY_CROP = 0.01
CROP_PAD_BINS = 2


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replot Experiment 1 Figure (a) from alignment_hist.csv only."
    )
    parser.add_argument("--csv", type=Path, default=HERE / "alignment_hist.csv")
    parser.add_argument("--output_stem", type=Path, default=HERE / "fig_a_alignment_distribution")
    return parser.parse_args(argv)


def load_alignment_hist(path: Path) -> dict[str, list[float]]:
    if path.suffix.lower() != ".csv":
        raise ValueError(f"Figure (a) accepts CSV only, got {path}")
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(
                {
                    "bin_left": float(row["bin_left"]),
                    "bin_right": float(row["bin_right"]),
                    "bin_center": float(row["bin_center"]),
                    "global_density": float(row["global_density"]),
                    "local_density": float(row["local_density"]),
                }
            )
    if not rows:
        raise ValueError(f"Empty alignment histogram: {path}")
    return {key: [row[key] for row in rows] for key in rows[0]}


def _crop_visible(
    global_density: list[float],
    local_density: list[float],
    threshold: float = DENSITY_CROP,
    pad_bins: int = CROP_PAD_BINS,
) -> tuple[int, int]:
    visible = [
        i
        for i, (g_val, l_val) in enumerate(zip(global_density, local_density))
        if max(g_val, l_val) >= threshold
    ]
    if not visible:
        return 0, len(global_density) - 1
    left = max(0, visible[0] - pad_bins)
    right = min(len(global_density) - 1, visible[-1] + pad_bins)
    return left, right


def _peak_index(values: list[float]) -> int:
    return max(range(len(values)), key=values.__getitem__)


def _apply_style() -> None:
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


def plot_alignment_distribution(hist: dict[str, list[float]], stem: Path) -> None:
    import matplotlib.pyplot as plt

    _apply_style()
    x = hist["bin_center"]
    g = hist["global_density"]
    loc = hist["local_density"]
    left, right = _crop_visible(g, loc)
    xs = x[left : right + 1]
    gs = g[left : right + 1]
    ls = loc[left : right + 1]

    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.fill_between(xs, gs, color=GLOBAL_COLOR, alpha=0.28, linewidth=0)
    ax.plot(xs, gs, color=GLOBAL_COLOR, lw=2.2)
    ax.fill_between(xs, ls, color=LOCAL_COLOR, alpha=0.28, linewidth=0)
    ax.plot(xs, ls, color=LOCAL_COLOR, lw=2.2)

    g_peak = _peak_index(gs)
    l_peak = _peak_index(ls)
    y_max = max(max(gs), max(ls))
    ax.text(
        xs[g_peak],
        gs[g_peak] + 0.08 * y_max,
        "Global",
        ha="center",
        va="bottom",
        color=GLOBAL_COLOR,
        fontsize=11,
    )
    ax.text(
        xs[l_peak],
        ls[l_peak] + 0.08 * y_max,
        "Local CSD",
        ha="center",
        va="bottom",
        color=LOCAL_COLOR,
        fontsize=11,
    )

    ax.set_xlabel("Alignment")
    ax.set_ylabel("Density")
    ax.set_xlim(xs[0], xs[-1])
    ax.set_ylim(0, y_max * 1.22)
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
    hist = load_alignment_hist(args.csv)
    plot_alignment_distribution(hist, args.output_stem)
    print(f"Figure (a) wrote {args.output_stem.with_suffix('.png')}")
    print(f"Figure (a) source CSV {args.csv}")


if __name__ == "__main__":
    main()
