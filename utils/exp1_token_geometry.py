from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


def _as_2d(hidden: torch.Tensor) -> torch.Tensor:
    if hidden.ndim != 2:
        raise ValueError(f"hidden must be [N, D], got {tuple(hidden.shape)}")
    return hidden


def displacements(hidden: torch.Tensor, safe_mean: torch.Tensor) -> torch.Tensor:
    hidden = _as_2d(hidden)
    return hidden - safe_mean.to(device=hidden.device, dtype=hidden.dtype).reshape(1, -1)


def cosine_alignment(
    displacement: torch.Tensor,
    direction: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    displacement = _as_2d(displacement)
    direction = direction.to(device=displacement.device, dtype=displacement.dtype)
    if direction.ndim == 1:
        direction = direction.unsqueeze(0).expand_as(displacement)
    elif direction.ndim != 2 or direction.shape != displacement.shape:
        raise ValueError("direction must be [D] or [N, D] matching displacements")
    denom = displacement.norm(dim=-1).clamp_min(eps) * direction.norm(dim=-1).clamp_min(eps)
    return (displacement * direction).sum(dim=-1) / denom


def concentration_ratio(displacement: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    displacement = _as_2d(displacement)
    if displacement.shape[0] == 0:
        return torch.tensor(float("nan"), device=displacement.device, dtype=displacement.dtype)
    mean_norm = displacement.norm(dim=-1).mean().clamp_min(eps)
    return displacement.mean(dim=0).norm() / mean_norm


def pairwise_cosine(vectors: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    if vectors.ndim != 2:
        raise ValueError(f"vectors must be [K, D], got {tuple(vectors.shape)}")
    unit = F.normalize(vectors, p=2, dim=-1, eps=eps)
    return unit @ unit.T


def global_direction_from_centers(
    centers: torch.Tensor,
    cluster_sizes: torch.Tensor,
    safe_mean: torch.Tensor,
) -> torch.Tensor:
    sizes = cluster_sizes.to(device=centers.device, dtype=centers.dtype).reshape(-1, 1)
    weight = sizes.sum().clamp_min(1.0)
    mu_harm = (centers * sizes).sum(dim=0) / weight
    return mu_harm - safe_mean.to(device=centers.device, dtype=centers.dtype)


def alignment_summary(
    values: torch.Tensor,
    tau: float = 0.5,
    low_tau: float = 0.0,
) -> dict[str, float]:
    flat = values.detach().float().reshape(-1)
    n = int(flat.numel())
    if n == 0:
        return {
            "n": 0,
            "mean": float("nan"),
            "std": float("nan"),
            "median": float("nan"),
            "frac_gt_tau": float("nan"),
            "frac_low": float("nan"),
            "tau": float(tau),
            "low_tau": float(low_tau),
        }
    std = float(flat.std(unbiased=n > 1)) if n else float("nan")
    return {
        "n": n,
        "mean": float(flat.mean()),
        "std": std,
        "median": float(torch.quantile(flat, 0.5)),
        "frac_gt_tau": float((flat > float(tau)).float().mean()),
        "frac_low": float((flat <= float(low_tau)).float().mean()),
        "tau": float(tau),
        "low_tau": float(low_tau),
    }


def _json_float(value: float) -> float:
    value = float(value)
    if np.isnan(value) or np.isinf(value):
        return value
    return value


def summarize_token_geometry(
    hidden: torch.Tensor,
    cluster_ids: torch.Tensor,
    safe_mean: torch.Tensor,
    local_vectors: torch.Tensor,
    cluster_sizes: torch.Tensor | None = None,
    centers: torch.Tensor | None = None,
    global_direction: torch.Tensor | None = None,
    tau: float = 0.5,
    low_tau: float = 0.0,
) -> dict[str, Any]:
    hidden = _as_2d(hidden)
    cluster_ids = cluster_ids.to(device=hidden.device, dtype=torch.long).reshape(-1)
    if cluster_ids.numel() != hidden.shape[0]:
        raise ValueError("cluster_ids length must match number of tokens")
    d = displacements(hidden, safe_mean)
    if global_direction is None:
        if centers is None or cluster_sizes is None:
            global_direction = d.mean(dim=0)
        else:
            global_direction = global_direction_from_centers(centers, cluster_sizes, safe_mean)
    local_for_token = local_vectors.to(device=hidden.device, dtype=hidden.dtype)[cluster_ids]
    a_global = cosine_alignment(d, global_direction)
    a_local = cosine_alignment(d, local_for_token)
    pairwise = pairwise_cosine(local_vectors.to(device=hidden.device, dtype=hidden.dtype))
    k = int(local_vectors.shape[0])
    offdiag = pairwise[~torch.eye(k, dtype=torch.bool, device=pairwise.device)]
    v_global_unit = F.normalize(global_direction.reshape(1, -1), p=2, dim=-1).squeeze(0)
    local_unit = F.normalize(local_vectors.to(dtype=hidden.dtype), p=2, dim=-1)
    cosine_to_global = (local_unit @ v_global_unit).detach().cpu().tolist()

    per_cluster = []
    local_concentrations = []
    for cluster_id in range(k):
        mask = cluster_ids == cluster_id
        n_k = int(mask.sum())
        if n_k == 0:
            r_k = float("nan")
            a_g_k = float("nan")
            a_l_k = float("nan")
        else:
            r_k = float(concentration_ratio(d[mask]))
            a_g_k = float(a_global[mask].mean())
            a_l_k = float(a_local[mask].mean())
            local_concentrations.append(r_k)
        per_cluster.append(
            {
                "cluster_id": cluster_id,
                "n": n_k,
                "alignment_to_global_mean": a_g_k,
                "alignment_to_local_mean": a_l_k,
                "concentration": r_k,
            }
        )

    payload = {
        "n_tokens": int(hidden.shape[0]),
        "num_clusters": k,
        "tau": float(tau),
        "low_tau": float(low_tau),
        "alignment": {
            "global": alignment_summary(a_global, tau=tau, low_tau=low_tau),
            "local": alignment_summary(a_local, tau=tau, low_tau=low_tau),
        },
        "concentration": {
            "global": float(concentration_ratio(d)),
            "local_mean": float(np.mean(local_concentrations)) if local_concentrations else float("nan"),
            "per_cluster": [row["concentration"] for row in per_cluster],
        },
        "pairwise_local_directions": {
            "mean_offdiag": float(offdiag.mean()) if offdiag.numel() else float("nan"),
            "median_offdiag": float(torch.quantile(offdiag.float(), 0.5)) if offdiag.numel() else float("nan"),
            "min_offdiag": float(offdiag.min()) if offdiag.numel() else float("nan"),
            "max_offdiag": float(offdiag.max()) if offdiag.numel() else float("nan"),
            "cosine_to_global": [float(x) for x in cosine_to_global],
        },
        "per_cluster": per_cluster,
    }
    return payload


def summarize_alignments_from_arrays(
    a_global: torch.Tensor,
    a_local: torch.Tensor,
    cluster_ids: torch.Tensor,
    disp_sum: torch.Tensor,
    disp_norm_sum: torch.Tensor,
    cluster_disp_sum: torch.Tensor,
    cluster_disp_norm_sum: torch.Tensor,
    cluster_n: torch.Tensor,
    local_vectors: torch.Tensor,
    global_direction: torch.Tensor,
    tau: float = 0.5,
    low_tau: float = 0.0,
) -> dict[str, Any]:
    a_global = a_global.float().reshape(-1)
    a_local = a_local.float().reshape(-1)
    cluster_ids = cluster_ids.long().reshape(-1)
    k = int(local_vectors.shape[0])
    n = int(a_global.numel())
    pairwise = pairwise_cosine(local_vectors.float())
    offdiag = pairwise[~torch.eye(k, dtype=torch.bool)]
    v_global_unit = F.normalize(global_direction.float().reshape(1, -1), p=2, dim=-1).squeeze(0)
    cosine_to_global = (F.normalize(local_vectors.float(), p=2, dim=-1) @ v_global_unit).tolist()

    global_r = float(disp_sum.float().norm() / disp_norm_sum.clamp_min(1e-8)) if n else float("nan")
    per_cluster = []
    local_rs = []
    for cluster_id in range(k):
        mask = cluster_ids == cluster_id
        n_k = int(cluster_n[cluster_id].item()) if cluster_n is not None else int(mask.sum())
        if n_k == 0:
            r_k = float("nan")
            a_g_k = float("nan")
            a_l_k = float("nan")
        else:
            r_k = float(cluster_disp_sum[cluster_id].float().norm() / cluster_disp_norm_sum[cluster_id].clamp_min(1e-8))
            a_g_k = float(a_global[mask].mean()) if int(mask.sum()) else float("nan")
            a_l_k = float(a_local[mask].mean()) if int(mask.sum()) else float("nan")
            local_rs.append(r_k)
        per_cluster.append(
            {
                "cluster_id": cluster_id,
                "n": n_k,
                "alignment_to_global_mean": a_g_k,
                "alignment_to_local_mean": a_l_k,
                "concentration": r_k,
            }
        )
    return {
        "n_tokens": n,
        "num_clusters": k,
        "tau": float(tau),
        "low_tau": float(low_tau),
        "alignment": {
            "global": alignment_summary(a_global, tau=tau, low_tau=low_tau),
            "local": alignment_summary(a_local, tau=tau, low_tau=low_tau),
        },
        "concentration": {
            "global": global_r,
            "local_mean": float(np.mean(local_rs)) if local_rs else float("nan"),
            "per_cluster": [row["concentration"] for row in per_cluster],
        },
        "pairwise_local_directions": {
            "mean_offdiag": float(offdiag.mean()) if offdiag.numel() else float("nan"),
            "median_offdiag": float(torch.quantile(offdiag.float(), 0.5)) if offdiag.numel() else float("nan"),
            "min_offdiag": float(offdiag.min()) if offdiag.numel() else float("nan"),
            "max_offdiag": float(offdiag.max()) if offdiag.numel() else float("nan"),
            "cosine_to_global": [float(x) for x in cosine_to_global],
        },
        "per_cluster": per_cluster,
    }


def token_pairwise_cosine_histogram(
    displacement: torch.Tensor,
    bins: int = 80,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Histogram of pairwise cosines among token displacements.

    For d_i = h_i - mu_safe, this summarizes cos(d_i, d_j) over i < j.
    """
    displacement = _as_2d(displacement).float()
    n = int(displacement.shape[0])
    if n < 2:
        raise ValueError("Need at least 2 displacements to compute pairwise cosine")
    if bins < 1:
        raise ValueError("bins must be positive")
    unit = F.normalize(displacement, p=2, dim=-1, eps=eps)
    gram = unit @ unit.T
    idx = torch.triu_indices(n, n, offset=1)
    pairs = gram[idx[0], idx[1]]
    edges = torch.linspace(-1.0, 1.0, bins + 1, dtype=pairs.dtype)
    hist = torch.histogram(pairs, bins=edges, density=True)
    density = hist.hist.detach().cpu().tolist()
    edges_list = edges.detach().cpu().tolist()
    centers = [0.5 * (edges_list[i] + edges_list[i + 1]) for i in range(bins)]
    return {
        "n_tokens": n,
        "n_pairs": int(pairs.numel()),
        "mean": float(pairs.mean().item()),
        "median": float(pairs.median().item()),
        "std": float(pairs.std(unbiased=False).item()) if pairs.numel() else float("nan"),
        "min": float(pairs.min().item()),
        "max": float(pairs.max().item()),
        "bin_left": edges_list[:-1],
        "bin_right": edges_list[1:],
        "bin_center": centers,
        "density": density,
    }


def write_token_pairwise_hist_csv(hist: dict[str, Any], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = ["bin_left,bin_right,bin_center,density"]
    for left, right, center, density in zip(
        hist["bin_left"],
        hist["bin_right"],
        hist["bin_center"],
        hist["density"],
    ):
        rows.append(f"{left:.6f},{right:.6f},{center:.6f},{float(density):.8f}")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def _apply_style() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.dpi": 300,
        }
    )


def _save_figure(fig, stem: Path) -> dict[str, Path]:
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    png = stem.with_suffix(".png")
    pdf = stem.with_suffix(".pdf")
    fig.savefig(png)
    fig.savefig(pdf)
    return {"png": png, "pdf": pdf}


def write_direction_heatmap_figure(
    pairwise: torch.Tensor | np.ndarray,
    stem: Path,
    vmin: float = 0.0,
    vmax: float = 1.0,
) -> dict[str, Path]:
    import matplotlib.pyplot as plt

    _apply_style()
    matrix = np.asarray(pairwise if not torch.is_tensor(pairwise) else pairwise.detach().cpu().numpy(), dtype=np.float64)
    k = int(matrix.shape[0])
    labels = [f"C{i}" for i in range(1, k + 1)]
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    image = ax.imshow(matrix, cmap="YlGnBu", vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xticks(range(k), labels=labels, rotation=45, ha="right")
    ax.set_yticks(range(k), labels=labels)
    ax.set_xlabel("Local CSD")
    ax.set_ylabel("Local CSD")
    ax.set_title("Pairwise cosine of local directions")
    for i in range(k):
        for j in range(k):
            value = matrix[i, j]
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
    paths = _save_figure(fig, stem)
    plt.close(fig)
    return paths


def _kde_curve(values: np.ndarray, grid: np.ndarray, max_samples: int = 20000, seed: int = 0) -> np.ndarray:
    from scipy.stats import gaussian_kde

    if values.size < 2 or float(np.std(values)) < 1e-8:
        density = np.zeros_like(grid)
        if values.size:
            center = float(values.mean())
            density[int(np.argmin(np.abs(grid - center)))] = 1.0
        return density
    if values.size > max_samples:
        rng = np.random.default_rng(seed)
        values = rng.choice(values, size=max_samples, replace=False)
    kde = gaussian_kde(values)
    return kde(grid)


def write_alignment_distribution_figure(
    a_global: torch.Tensor | np.ndarray,
    a_local: torch.Tensor | np.ndarray,
    stem: Path,
) -> dict[str, Path]:
    import matplotlib.pyplot as plt

    _apply_style()
    g = np.asarray(a_global if not torch.is_tensor(a_global) else a_global.detach().cpu().numpy(), dtype=np.float64).reshape(-1)
    loc = np.asarray(a_local if not torch.is_tensor(a_local) else a_local.detach().cpu().numpy(), dtype=np.float64).reshape(-1)
    lo = float(min(g.min(initial=0.0), loc.min(initial=0.0), -0.2))
    hi = float(max(g.max(initial=1.0), loc.max(initial=1.0), 1.0))
    grid = np.linspace(lo, hi, 512)
    g_density = _kde_curve(g, grid)
    l_density = _kde_curve(loc, grid)

    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    ax.fill_between(grid, g_density, color="#4C78A8", alpha=0.28, linewidth=0)
    ax.plot(grid, g_density, color="#4C78A8", lw=2.0, label="Global CSD")
    ax.fill_between(grid, l_density, color="#F58518", alpha=0.28, linewidth=0)
    ax.plot(grid, l_density, color="#F58518", lw=2.0, label="Assigned Local CSD")
    ax.axvline(float(g.mean()), color="#4C78A8", ls="--", lw=1.1, alpha=0.9)
    ax.axvline(float(loc.mean()), color="#F58518", ls="--", lw=1.1, alpha=0.9)
    ax.set_xlabel(r"$\cos(d_i, v)$")
    ax.set_ylabel("Density")
    ax.set_xlim(lo, hi)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    paths = _save_figure(fig, stem)
    plt.close(fig)
    return paths


def write_combined_exp1_figure(
    a_global: torch.Tensor | np.ndarray,
    a_local: torch.Tensor | np.ndarray,
    pairwise: torch.Tensor | np.ndarray,
    stem: Path,
) -> dict[str, Path]:
    import matplotlib.pyplot as plt

    _apply_style()
    g = np.asarray(a_global if not torch.is_tensor(a_global) else a_global.detach().cpu().numpy(), dtype=np.float64).reshape(-1)
    loc = np.asarray(a_local if not torch.is_tensor(a_local) else a_local.detach().cpu().numpy(), dtype=np.float64).reshape(-1)
    matrix = np.asarray(pairwise if not torch.is_tensor(pairwise) else pairwise.detach().cpu().numpy(), dtype=np.float64)
    k = int(matrix.shape[0])
    labels = [f"C{i}" for i in range(1, k + 1)]
    lo = float(min(g.min(initial=0.0), loc.min(initial=0.0), -0.2))
    hi = float(max(g.max(initial=1.0), loc.max(initial=1.0), 1.0))
    grid = np.linspace(lo, hi, 512)

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4), gridspec_kw={"width_ratios": [1.05, 1.0]})
    ax = axes[0]
    g_density = _kde_curve(g, grid)
    l_density = _kde_curve(loc, grid)
    ax.fill_between(grid, g_density, color="#4C78A8", alpha=0.28, linewidth=0)
    ax.plot(grid, g_density, color="#4C78A8", lw=2.0, label="Global CSD")
    ax.fill_between(grid, l_density, color="#F58518", alpha=0.28, linewidth=0)
    ax.plot(grid, l_density, color="#F58518", lw=2.0, label="Assigned Local CSD")
    ax.axvline(float(g.mean()), color="#4C78A8", ls="--", lw=1.1, alpha=0.9)
    ax.axvline(float(loc.mean()), color="#F58518", ls="--", lw=1.1, alpha=0.9)
    ax.set_xlabel(r"$\cos(d_i, v)$")
    ax.set_ylabel("Density")
    ax.set_xlim(lo, hi)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(-0.12, 1.06, "(a)", transform=ax.transAxes, fontsize=12, fontweight="bold")

    ax = axes[1]
    image = ax.imshow(matrix, cmap="YlGnBu", vmin=0.0, vmax=1.0, interpolation="nearest")
    ax.set_xticks(range(k), labels=labels, rotation=45, ha="right")
    ax.set_yticks(range(k), labels=labels)
    ax.set_xlabel("Local CSD")
    ax.set_ylabel("Local CSD")
    for i in range(k):
        for j in range(k):
            value = matrix[i, j]
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=5.8 if k >= 10 else 8,
                color="white" if value >= 0.72 else "#1b1e23",
            )
    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"$\cos(v_k, v_l)$")
    ax.text(-0.12, 1.06, "(b)", transform=ax.transAxes, fontsize=12, fontweight="bold")
    fig.tight_layout()
    paths = _save_figure(fig, stem)
    plt.close(fig)
    return paths


def _fmt(value: float, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and (np.isnan(value) or np.isinf(value))):
        return "—"
    return f"{value:.{digits}f}"


def _pct(value: float, digits: int = 1) -> str:
    if value is None or (isinstance(value, float) and (np.isnan(value) or np.isinf(value))):
        return "—"
    return f"{100.0 * value:.{digits}f}%"


def write_exp1_tables(payload: dict[str, Any], pairwise: torch.Tensor | np.ndarray, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    g = payload["alignment"]["global"]
    loc = payload["alignment"]["local"]
    pairwise_stats = payload["pairwise_local_directions"]
    lines = [
        "# Experiment 1 quantitative tables",
        "",
        f"- Tokens: `{payload.get('n_tokens')}`",
        f"- Clusters: `{payload.get('num_clusters')}`",
        f"- High-alignment threshold τ = `{payload.get('tau', 0.5)}`",
        f"- Low-alignment threshold = `{payload.get('low_tau', 0.0)}`",
        "",
        "## Result A. Alignment to Global CSD",
        "",
        "| Representation group | Alignment to Global CSD ↑ | Std ↓ | Low-alignment tokens ↓ |",
        "| -------------------- | ------------------------: | ----: | ---------------------: |",
        (
            f"| All harmful tokens | **{_fmt(g['mean'])} ± {_fmt(g['std'])}** | "
            f"**{_fmt(g['std'])}** | **{_pct(g['frac_low'])}** |"
        ),
    ]
    for row in payload.get("per_cluster", []):
        lines.append(
            f"| Cluster {int(row['cluster_id']) + 1} (n={row['n']}) | {_fmt(row['alignment_to_global_mean'])} | — | — |"
        )
    lines.extend(
        [
            "",
            "## Result B. Global vs assigned Local CSD",
            "",
            "| Metric | Global CSD | Assigned Local CSD |",
            "| ------ | ---------: | -----------------: |",
            f"| Mean token-direction alignment ↑ | {_fmt(g['mean'])} ± {_fmt(g['std'])} | **{_fmt(loc['mean'])} ± {_fmt(loc['std'])}** |",
            f"| Median alignment ↑ | {_fmt(g['median'])} | **{_fmt(loc['median'])}** |",
            f"| Alignment std ↓ | {_fmt(g['std'])} | **{_fmt(loc['std'])}** |",
            f"| % tokens with cosine > τ ↑ | {_pct(g['frac_gt_tau'])} | **{_pct(loc['frac_gt_tau'])}** |",
            "",
            "## Result C. Local directions are distinct",
            "",
            "| Quantity | Result |",
            "| -------- | -----: |",
            f"| Mean pairwise cosine between local directions | **{_fmt(pairwise_stats['mean_offdiag'])}** |",
            f"| Median pairwise cosine | **{_fmt(pairwise_stats['median_offdiag'])}** |",
            f"| Min / Max | **{_fmt(pairwise_stats['min_offdiag'])} / {_fmt(pairwise_stats['max_offdiag'])}** |",
        ]
    )
    for idx, value in enumerate(pairwise_stats.get("cosine_to_global", []), start=1):
        lines.append(f"| Cosine(Global, Local-{idx}) | {_fmt(value)} |")
    lines.extend(
        [
            "",
            "## Result D. Direction concentration",
            "",
            "| Geometry | Direction concentration ↑ |",
            "| -------- | ------------------------: |",
            f"| All harmful tokens globally | **{_fmt(payload['concentration']['global'])}** |",
        ]
    )
    for row in payload.get("per_cluster", []):
        lines.append(
            f"| Cluster {int(row['cluster_id']) + 1} (n={row['n']}) | {_fmt(row['concentration'])} |"
        )
    lines.append(
        f"| Mean over local clusters | **{_fmt(payload['concentration']['local_mean'])}** |"
    )
    matrix = np.asarray(pairwise if not torch.is_tensor(pairwise) else pairwise.detach().cpu().numpy())
    k = int(matrix.shape[0])
    header = "|  | " + " | ".join(f"C{i}" for i in range(1, k + 1)) + " |"
    sep = "| --- |" + " --- |" * k
    lines.extend(["", "## Pairwise cosine matrix", "", header, sep])
    for i in range(k):
        cells = " | ".join(_fmt(matrix[i, j]) for j in range(k))
        lines.append(f"| C{i + 1} | {cells} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def dump_json(payload: dict[str, Any], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=True), encoding="utf-8")
    return path
