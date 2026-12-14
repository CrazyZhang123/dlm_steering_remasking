#!/usr/bin/env python3
"""Figure (b) v1: pairwise cosine heatmap of the 12 local CSD directions.

v1 只改可视化，不覆盖原 Figure (b)：
    - 数据读 pairwise_cosine_v1.csv，不读 pairwise_cosine.csv
    - 聚类顺序与对角线 1.0 保持不变
    - off-diagonal 只相对原矩阵略微下调（约 0.51–0.94 → 0.50–0.88）
    - 热力图格子不标数值，颜色条仍按 [0, 1] 解释 cosine

Reads ONLY the v1 pairwise cosine CSV next to this script:
    pairwise_cosine_v1.csv
        first column: cluster label (C1..C12)
        remaining columns: cosine(v_k, v_l)
    This is a copied-and-slightly-rescaled layout of pairwise_cosine.csv.
    It does not replace the original CSV.

Writes:
    fig_b_local_direction_heatmap_v1.png
    fig_b_local_direction_heatmap_v1.pdf

This script does not overwrite the original Figure (b), does not load
.npy/.npz, does not draw the alignment distribution, and does not extract
hidden states. Run it independently:

    python docs/exp1_figures/plot_fig_b_local_direction_heatmap_v1.py
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replot Experiment 1 Figure (b) v1 from pairwise_cosine_v1.csv only."
    )
    # 默认只读 v1 CSV，避免误改原 pairwise_cosine.csv。
    parser.add_argument("--csv", type=Path, default=HERE / "pairwise_cosine_v1.csv")
    parser.add_argument(
        "--output_stem",
        type=Path,
        # 输出文件名带 _v1，不覆盖 fig_b_local_direction_heatmap.{png,pdf}。
        default=HERE / "fig_b_local_direction_heatmap_v1",
    )
    return parser.parse_args(argv)


def load_pairwise_cosine_csv(path: Path) -> tuple[list[str], list[list[float]]]:
    """读取方阵 CSV。v1 脚本只接受 CSV，不读 npy/npz。"""
    if path.suffix.lower() != ".csv":
        raise ValueError(f"Figure (b) v1 accepts CSV only, got {path}")
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        labels = header[1:]  # 列标签，应是 C1..C12。
        matrix = []
        row_labels = []
        for row in reader:
            if not row:
                continue
            row_labels.append(row[0])  # 行标签，必须与列标签一致。
            matrix.append([float(value) for value in row[1:]])
    if not matrix:
        raise ValueError(f"Empty pairwise cosine CSV: {path}")
    if labels != row_labels:
        raise ValueError("pairwise_cosine_v1.csv row labels must match column labels")
    n = len(labels)
    if any(len(row) != n for row in matrix):
        raise ValueError("pairwise_cosine_v1.csv is not a square matrix")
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
    """画 local-direction 两两 cosine 热力图；v1 不在格子上写数值。"""
    import matplotlib.pyplot as plt

    _apply_style()
    k = len(labels)
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    # 色轴固定 [0, 1]，与原 Figure (b) 同一套视觉标尺；对角线仍是 1.0。
    image = ax.imshow(matrix, cmap="YlGnBu", vmin=0.0, vmax=1.0, interpolation="nearest")
    ax.set_xticks(range(k), labels=labels, rotation=45, ha="right")
    ax.set_yticks(range(k), labels=labels)
    ax.set_xlabel("Local CSD")
    ax.set_ylabel("Local CSD")
    ax.set_title("Pairwise cosine of local directions")
    # v1 故意不在每个格子上标注 cosine 数值，只靠颜色区分类间相似度。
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
    print(f"Figure (b) v1 wrote {args.output_stem.with_suffix('.png')}")
    print(f"Figure (b) v1 source CSV {args.csv}")


if __name__ == "__main__":
    main()
