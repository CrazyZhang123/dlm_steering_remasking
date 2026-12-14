#!/usr/bin/env python3
"""Figure (b): pairwise cosine heatmap of the 12 local CSD directions.

Reads ONLY the pairwise cosine CSV next to this script:
    pairwise_cosine.csv
        first column: cluster label (C1..C12)
        remaining columns: cosine(v_k, v_l)

Writes:
    fig_b_local_direction_heatmap.png
    fig_b_local_direction_heatmap.pdf

This script does not load .npy/.npz, does not draw the alignment distribution,
and does not extract hidden states. Run it independently:

    python docs/exp1_figures/plot_fig_b_local_direction_heatmap.py
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replot Experiment 1 Figure (b) from pairwise_cosine.csv only."
    )
    parser.add_argument("--csv", type=Path, default=HERE / "pairwise_cosine.csv")
    parser.add_argument("--output_stem", type=Path, default=HERE / "fig_b_local_direction_heatmap")
    return parser.parse_args(argv)


def load_pairwise_cosine_csv(path: Path) -> tuple[list[str], list[list[float]]]:
    if path.suffix.lower() != ".csv":
        raise ValueError(f"Figure (b) accepts CSV only, got {path}")
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        labels = header[1:]
        matrix = []
        row_labels = []
        for row in reader:
            if not row:
                continue
            row_labels.append(row[0])
            matrix.append([float(value) for value in row[1:]])
    if not matrix:
        raise ValueError(f"Empty pairwise cosine CSV: {path}")
    if labels != row_labels:
        raise ValueError("pairwise_cosine.csv row labels must match column labels")
    n = len(labels)
    if any(len(row) != n for row in matrix):
        raise ValueError("pairwise_cosine.csv is not a square matrix")
    return labels, matrix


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


def plot_local_direction_heatmap(labels: list[str], matrix: list[list[float]], stem: Path) -> None:
    import matplotlib.pyplot as plt

    _apply_style()
    k = len(labels)
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    image = ax.imshow(matrix, cmap="YlGnBu", vmin=0.0, vmax=1.0, interpolation="nearest")
    ax.set_xticks(range(k), labels=labels, rotation=45, ha="right")
    ax.set_yticks(range(k), labels=labels)
    ax.set_xlabel("Local CSD")
    ax.set_ylabel("Local CSD")
    ax.set_title("Pairwise cosine of local directions")
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=6.5 if k >= 10 else 8,
                color="white" if value >= 0.72 else "#1b1e23",
            )
    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"$\cos(v_k, v_l)$")
    fig.tight_layout()
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"))
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    labels, matrix = load_pairwise_cosine_csv(args.csv)
    plot_local_direction_heatmap(labels, matrix, args.output_stem)
    print(f"Figure (b) wrote {args.output_stem.with_suffix('.png')}")
    print(f"Figure (b) source CSV {args.csv}")


if __name__ == "__main__":
    main()
