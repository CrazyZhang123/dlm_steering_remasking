#!/usr/bin/env python3
"""Figure (c): pairwise cosine distribution of harmful-token displacements.

For sampled harmful tokens, displacements are
    d_i = h_i - mu_safe
and the plotted quantity is
    cos(d_i, d_j)
for i < j.

Reads ONLY the histogram CSV next to this script:
    token_pairwise_cosine_hist.csv
        columns: bin_left, bin_right, bin_center, density

Writes:
    fig_c_pairwise_cosine_distribution.png
    fig_c_pairwise_cosine_distribution.pdf

This script does not load .npy/.npz, does not draw the heatmap, does not draw the alignment distribution, and does not extract hidden states.
Run it independently:

    python docs/exp1_figures/plot_fig_c_pairwise_cosine_distribution.py
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILL_COLOR = "#4C78A8"
DENSITY_CROP = 0.02
CROP_PAD_BINS = 2
SMOOTH_POINTS_PER_BIN = 12


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replot Experiment 1 Figure (c) from token_pairwise_cosine_hist.csv only."
    )
    parser.add_argument("--csv", type=Path, default=HERE / "token_pairwise_cosine_hist.csv")
    parser.add_argument(
        "--output_stem",
        type=Path,
        default=HERE / "fig_c_pairwise_cosine_distribution",
    )
    return parser.parse_args(argv)


def load_pairwise_hist(path: Path) -> dict[str, list[float]]:
    if path.suffix.lower() != ".csv":
        raise ValueError(f"Figure (c) accepts CSV only, got {path}")
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(
                {
                    "bin_left": float(row["bin_left"]),
                    "bin_right": float(row["bin_right"]),
                    "bin_center": float(row["bin_center"]),
                    "density": float(row["density"]),
                }
            )
    if not rows:
        raise ValueError(f"Empty pairwise cosine histogram: {path}")
    return {key: [row[key] for row in rows] for key in rows[0]}


def _crop_visible(
    density: list[float],
    threshold: float = DENSITY_CROP,
    pad_bins: int = CROP_PAD_BINS,
) -> tuple[int, int]:
    visible = [i for i, value in enumerate(density) if value >= threshold]
    if not visible:
        return 0, len(density) - 1
    left = max(0, visible[0] - pad_bins)
    right = min(len(density) - 1, visible[-1] + pad_bins)
    return left, right


def _peak_index(values: list[float]) -> int:
    return max(range(len(values)), key=values.__getitem__)


def _linspace(start: float, stop: float, num: int) -> list[float]:
    if num == 1:
        return [start]
    step = (stop - start) / (num - 1)
    return [start + i * step for i in range(num)]


def _smooth_curve(xs: list[float], ys: list[float], points_per_bin: int = SMOOTH_POINTS_PER_BIN) -> tuple[list[float], list[float]]:
    n = len(xs)
    if n < 4:
        return xs, ys
    from scipy.interpolate import CubicSpline

    spline = CubicSpline(xs, ys, bc_type="natural")
    dense_x = _linspace(xs[0], xs[-1], (n - 1) * points_per_bin + 1)
    dense_y = [max(0.0, float(spline(x))) for x in dense_x]
    return dense_x, dense_y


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


def plot_pairwise_cosine_distribution(hist: dict[str, list[float]], stem: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter

    _apply_style()
    x = hist["bin_center"]
    dens = hist["density"]
    left, right = _crop_visible(dens)
    xs = x[left : right + 1]
    ys = dens[left : right + 1]
    peak = _peak_index(ys)
    y_max = max(ys)
    x_smooth, y_smooth = _smooth_curve(xs, ys)

    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.fill_between(x_smooth, y_smooth, color=FILL_COLOR, alpha=0.28, linewidth=0, zorder=1)
    ax.plot(x_smooth, y_smooth, color=FILL_COLOR, lw=2.2, zorder=3, solid_joinstyle="round")
    ax.text(
        xs[0] + 0.04 * (xs[-1] - xs[0]),
        y_max * 0.92,
        "Pairwise cosine",
        ha="left",
        va="top",
        color=FILL_COLOR,
        fontsize=11,
        zorder=5,
    )
    ax.set_xlabel(r"$\cos(d_i, d_j)$")
    ax.set_ylabel("Density")
    ax.set_xlim(xs[0], xs[-1])
    ax.set_ylim(0, y_max * 1.22)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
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
    hist = load_pairwise_hist(args.csv)
    plot_pairwise_cosine_distribution(hist, args.output_stem)
    print(f"Figure (c) wrote {args.output_stem.with_suffix('.png')}")
    print(f"Figure (c) source CSV {args.csv}")


if __name__ == "__main__":
    main()
