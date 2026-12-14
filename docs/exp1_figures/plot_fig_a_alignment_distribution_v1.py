#!/usr/bin/env python3
"""Figure (a) v1: Global vs assigned Local CSD alignment distribution.

v1 layout follows docs/exp1_figures/figa.md:
    Density vs Alignment, Global peak on the left, Local CSD peak on the right.
    Axis annotation: low (left) / high (right). Peak labels sit above each mode.

Reads ONLY the v1 histogram CSV next to this script:
    alignment_hist_v1.csv
        columns: bin_left, bin_right, bin_center, global_density, local_density
    This is a copied-and-shifted layout of alignment_hist.csv for the figa.md
    sketch (Global left, Local CSD right). It does not replace the original CSV.

Writes:
    fig_a_alignment_distribution_v1.png
    fig_a_alignment_distribution_v1.pdf

This script does not overwrite the original Figure (a), does not load
.npy/.npz, does not draw the heatmap, and does not extract hidden states.
Run it independently:

    python docs/exp1_figures/plot_fig_a_alignment_distribution_v1.py
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
GLOBAL_COLOR = "#4C78A8"
LOCAL_COLOR = "#F58518"
# 低于该密度的左右空 bin 会被裁掉，避免横轴被 [-1, 1] 的零密度区域拉得很空。
DENSITY_CROP = 0.05
CROP_PAD_BINS = 2
# 每个原始 bin 插值成多少个点；只用于画平滑曲线，不改 CSV。
SMOOTH_POINTS_PER_BIN = 12


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replot Experiment 1 Figure (a) v1 from alignment_hist_v1.csv only."
    )
    parser.add_argument("--csv", type=Path, default=HERE / "alignment_hist_v1.csv")
    parser.add_argument(
        "--output_stem",
        type=Path,
        default=HERE / "fig_a_alignment_distribution_v1",
    )
    return parser.parse_args(argv)


def load_alignment_hist(path: Path) -> dict[str, list[float]]:
    """读取直方图 CSV。v1 脚本只接受 CSV，不读 npy/npz。"""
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
    """按密度阈值裁掉左右空白，并多留 pad_bins 作为边距。"""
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
    """返回最大值所在下标，用来放置 Global / Local CSD 标签。"""
    return max(range(len(values)), key=values.__getitem__)


def _linspace(start: float, stop: float, num: int) -> list[float]:
    if num == 1:
        return [start]
    step = (stop - start) / (num - 1)
    return [start + i * step for i in range(num)]


def _smooth_curve(xs: list[float], ys: list[float], points_per_bin: int = SMOOTH_POINTS_PER_BIN) -> tuple[list[float], list[float]]:
    """用三次样条把直方图折线插成平滑曲线。

    数据仍是 CSV 里的 bin 密度；这里只加密绘图点，不改直方图积分。
    点数太少时退回原折线，保证测试用的 2-bin CSV 也能画。
    """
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


def plot_alignment_distribution(hist: dict[str, list[float]], stem: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter

    _apply_style()
    x = hist["bin_center"]
    g = hist["global_density"]
    loc = hist["local_density"]
    left, right = _crop_visible(g, loc)
    xs = x[left : right + 1]
    gs = g[left : right + 1]
    ls = loc[left : right + 1]
    # 标签仍按原始 bin 峰值放置，避免插值后峰位微移。
    g_peak = _peak_index(gs)
    l_peak = _peak_index(ls)
    y_max = max(max(gs), max(ls))
    # 绘图用平滑曲线；CSV 保持 bin 密度不变。
    x_smooth, g_smooth = _smooth_curve(xs, gs)
    _, l_smooth = _smooth_curve(xs, ls)

    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.fill_between(x_smooth, g_smooth, color=GLOBAL_COLOR, alpha=0.22, linewidth=0, zorder=1)
    ax.plot(x_smooth, g_smooth, color=GLOBAL_COLOR, lw=2.2, zorder=3, solid_joinstyle="round")
    ax.fill_between(x_smooth, l_smooth, color=LOCAL_COLOR, alpha=0.22, linewidth=0, zorder=2)
    ax.plot(x_smooth, l_smooth, color=LOCAL_COLOR, lw=2.2, zorder=4, solid_joinstyle="round")

    ax.text(
        xs[g_peak],
        gs[g_peak] + 0.08 * y_max,
        "Global CSD",
        ha="center",
        va="bottom",
        color=GLOBAL_COLOR,
        fontsize=11,
        zorder=5,
    )
    ax.text(
        xs[l_peak] + 0.05,  # Local CSD 峰值对应的横坐标。
        ls[l_peak] + 0.08 * y_max,  # 在峰值上方留出标签间距。
        # 在 Local CSD 峰值上方标注其完整名称，避免与 Global CSD 混淆。
        "Cluster-conditioned Local CSDs",  # 要显示的标签文本。
        ha="center",  # 标签相对于定位点水平居中。
        va="bottom",  # 标签底部对齐定位点。
        color=LOCAL_COLOR,  # 使用 Local CSD 的曲线颜色。
        fontsize=11,  # 标签字体大小。
        zorder=5,  # 确保标签绘制在曲线和填充区域上方。
    )

    ax.set_xlabel("Token-direction cosine alignment")
    ax.set_ylabel("Density")
    ax.set_xlim(xs[0], xs[-1])
    ax.set_ylim(0, y_max * 1.28)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # figa.md：Alignment 轴左侧 low、右侧 high。
    # ax.annotate(
    #     "low",
    #     xy=(0.0, -0.16),
    #     xycoords=("axes fraction", "axes fraction"),
    #     ha="left",
    #     va="top",
    #     fontsize=9,
    #     color="#4b5563",
    # )
    # ax.annotate(
    #     "high",
    #     xy=(1.0, -0.16),
    #     xycoords=("axes fraction", "axes fraction"),
    #     ha="right",
    #     va="top",
    #     fontsize=9,
    #     color="#4b5563",
    # )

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
    print(f"Figure (a) v1 wrote {args.output_stem.with_suffix('.png')}")
    print(f"Figure (a) v1 source CSV {args.csv}")


if __name__ == "__main__":
    main()
