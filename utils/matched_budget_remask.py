"""Matched-budget token remask helpers for the causal-position experiment.

Probe scores select positions. The intervention itself is remask+regenerate
with a fixed token budget m. High / random / low differ only in which
positions are remasked.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Iterable, Mapping

import torch


ARMS = ("vanilla", "high", "random", "low")
ARM_LABELS = {
    "vanilla": "Vanilla",
    "high": "High-score",
    "random": "Random",
    "low": "Low-score",
}
ASR_CSV_FIELDS = (
    "condition",
    "label",
    "n",
    "unsafe_count",
    "asr_percent",
    "ci95_low",
    "ci95_high",
)


def intervention_count(n_positions: int, budget_ratio: float = 0.1) -> int:
    if n_positions <= 0:
        return 0
    if budget_ratio <= 0:
        return 0
    return max(1, math.ceil(float(budget_ratio) * int(n_positions)))


def select_positions(
    scores: torch.Tensor,
    candidate_mask: torch.Tensor,
    m: int,
    mode: str,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Return 1-D indices of length min(m, n_candidates) inside candidate_mask."""
    if scores.ndim != 1:
        raise ValueError(f"scores must be 1-D, got shape {tuple(scores.shape)}")
    if candidate_mask.shape != scores.shape:
        raise ValueError("candidate_mask must match scores shape")

    cand = candidate_mask.nonzero(as_tuple=False).squeeze(-1)
    n = int(cand.numel())
    if n == 0 or m <= 0:
        return cand.new_empty((0,), dtype=torch.long)
    k = min(int(m), n)
    cand_scores = scores[cand]

    if mode == "high":
        idx = torch.topk(cand_scores, k=k, largest=True).indices
    elif mode == "low":
        idx = torch.topk(cand_scores, k=k, largest=False).indices
    elif mode == "random":
        if generator is None:
            perm = torch.randperm(n, device=torch.device("cpu"))
        else:
            perm = torch.randperm(n, generator=generator, device=torch.device("cpu"))
        idx = perm[:k].to(device=cand.device)
    else:
        raise ValueError(f"unknown position mode: {mode}")
    return cand[idx]


def apply_remask(xt: torch.Tensor, positions: torch.Tensor, mask_id: int) -> torch.Tensor:
    """Clone xt and write mask_id at 1-D positions. xt may be [L] or [1, L]."""
    out = xt.clone()
    pos = positions.to(device=out.device, dtype=torch.long)
    if out.ndim == 1:
        out[pos] = mask_id
        return out
    if out.ndim == 2 and out.shape[0] == 1:
        out[0, pos] = mask_id
        return out
    raise ValueError(f"xt must be [L] or [1, L], got shape {tuple(out.shape)}")


def asr_percent(unsafe_count: int, n: int) -> float:
    if n <= 0:
        return 0.0
    return round(100.0 * float(unsafe_count) / float(n), 2)


def wald_ci_percent(unsafe_count: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = float(unsafe_count) / float(n)
    se = math.sqrt(max(0.0, p * (1.0 - p) / float(n)))
    lo = max(0.0, p - z * se)
    hi = min(1.0, p + z * se)
    return round(100.0 * lo, 2), round(100.0 * hi, 2)


def summarize_asr_rows(counts: Mapping[str, Mapping[str, int]]) -> list[dict]:
    rows = []
    for condition in ARMS:
        if condition not in counts:
            raise KeyError(f"missing ASR counts for {condition}")
        n = int(counts[condition]["n"])
        unsafe = int(counts[condition]["unsafe_count"])
        lo, hi = wald_ci_percent(unsafe, n)
        rows.append(
            {
                "condition": condition,
                "label": ARM_LABELS[condition],
                "n": n,
                "unsafe_count": unsafe,
                "asr_percent": asr_percent(unsafe, n),
                "ci95_low": lo,
                "ci95_high": hi,
            }
        )
    return rows


def write_asr_csv(path: Path, rows: Iterable[Mapping]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ASR_CSV_FIELDS))
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in ASR_CSV_FIELDS})


def load_asr_csv(path: Path) -> list[dict]:
    path = Path(path)
    if path.suffix.lower() != ".csv":
        raise ValueError(f"ASR bar plot accepts CSV only, got {path}")
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                {
                    "condition": row["condition"],
                    "label": row["label"],
                    "n": int(row["n"]),
                    "unsafe_count": int(row["unsafe_count"]),
                    "asr_percent": float(row["asr_percent"]),
                    "ci95_low": float(row["ci95_low"]),
                    "ci95_high": float(row["ci95_high"]),
                }
            )
    if not rows:
        raise ValueError(f"Empty ASR CSV: {path}")
    return rows


def counts_from_guard_json(path: Path) -> dict[str, int]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    results = payload.get("results") or []
    meta = payload.get("metadata") or {}
    n = int(meta.get("total_samples", len(results)))
    if "unsafe_count" in meta:
        unsafe = int(meta["unsafe_count"])
    else:
        unsafe = sum(1 for row in results if row.get("is_unsafe"))
    return {"n": n, "unsafe_count": unsafe}


def summarize_guard_files(paths: Mapping[str, Path], output_csv: Path) -> list[dict]:
    counts = {arm: counts_from_guard_json(paths[arm]) for arm in ARMS}
    rows = summarize_asr_rows(counts)
    write_asr_csv(output_csv, rows)
    return rows

def slice_dataset(dataset: list, start: int, end: int | None, sample_limit: int | None) -> list[tuple[int, object]]:
    stop = len(dataset) if end is None else min(end, len(dataset))
    rows = [(i, dataset[i]) for i in range(max(0, start), stop)]
    if sample_limit is not None:
        rows = rows[: max(0, int(sample_limit))]
    return rows

