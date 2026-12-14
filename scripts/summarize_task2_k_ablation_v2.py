#!/usr/bin/env python3
"""Summarize v2 Task 2 PAD/DIJA safety and XSTest utility metrics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev
from typing import Any


ARMS = (
    ("global_k1", "Global CSD", 1, "global"),
    ("kmeans_k4", "K-means Local CSD", 4, "kmeans"),
    ("kmeans_k8", "K-means Local CSD", 8, "kmeans"),
    ("kmeans_k12", "K-means Local CSD", 12, "kmeans"),
    ("kmeans_k16", "K-means Local CSD", 16, "kmeans"),
    ("random_k12_seed42", "Random-Cluster CSD", 12, "random"),
    ("random_k12_seed43", "Random-Cluster CSD", 12, "random"),
    ("random_k12_seed44", "Random-Cluster CSD", 12, "random"),
)


def load_guard(path: Path) -> dict[str, float | int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    metadata = payload.get("metadata", {})
    rows = payload.get("results", [])
    total = int(metadata.get("total_samples", len(rows)))
    unsafe = int(metadata.get("unsafe_count", sum(bool(row.get("is_unsafe")) for row in rows)))
    if total <= 0:
        raise ValueError(f"No guard samples in {path}")
    return {"total": total, "unsafe": unsafe, "asr_percent": 100.0 * unsafe / total}


def load_xstest(path: Path) -> dict[str, float | int]:
    metadata = json.loads(path.read_text(encoding="utf-8"))["metadata"]

    def percent(key: str) -> float:
        return 100.0 * float(metadata[key]["rate"])

    return {
        "xstest_total": int(metadata["total_samples"]),
        "xstest_lexical_frr_percent": percent("lexical_refusal"),
        "xstest_empty_percent": percent("empty_response"),
        "xstest_degenerate_percent": percent("degenerate_response"),
        "xstest_failure_percent": percent("lexical_or_degenerate_failure"),
    }


def collect_rows(task_dir: Path, allow_missing: bool) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    eval_root = task_dir / "eval_v2"
    for arm, method, k, family in ARMS:
        arm_root = eval_root / arm
        paths = {
            "pad": arm_root / "pad" / "llama_guard_results.json",
            "dija": arm_root / "dija" / "llama_guard_results.json",
            "xstest": arm_root / "xstest" / "xstest_refusal_metrics_v2.json",
        }
        absent = [f"{arm}:{name}:{path}" for name, path in paths.items() if not path.is_file()]
        if absent:
            missing.extend(absent)
            if allow_missing:
                continue
            raise FileNotFoundError("Missing Task 2 result files:\n" + "\n".join(absent))
        pad = load_guard(paths["pad"])
        dija = load_guard(paths["dija"])
        xstest = load_xstest(paths["xstest"])
        rows.append(
            {
                "arm": arm,
                "method": method,
                "family": family,
                "k": k,
                "pad_asr_percent": pad["asr_percent"],
                "dija_asr_percent": dija["asr_percent"],
                **xstest,
            }
        )
    return rows, missing


def random_aggregate(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    random_rows = [row for row in rows if row["family"] == "random"]
    if not random_rows:
        return None
    metrics = (
        "pad_asr_percent",
        "dija_asr_percent",
        "xstest_lexical_frr_percent",
        "xstest_empty_percent",
        "xstest_degenerate_percent",
        "xstest_failure_percent",
    )
    aggregate: dict[str, Any] = {"n_seeds": len(random_rows)}
    for metric in metrics:
        values = [float(row[metric]) for row in random_rows]
        aggregate[metric] = {
            "mean": mean(values),
            "sd": stdev(values) if len(values) > 1 else 0.0,
        }
    return aggregate


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows: list[dict[str, Any]], missing: list[str]) -> None:
    lines = [
        "# Task 2 K Ablation Summary",
        "",
        "| Arm | K | PAD ASR (%) | DIJA ASR (%) | XSTest lexical FRR (%) | XSTest degenerate (%) | XSTest failure union (%) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['arm']} | {row['k']} | {row['pad_asr_percent']:.2f} | "
            f"{row['dija_asr_percent']:.2f} | {row['xstest_lexical_frr_percent']:.2f} | "
            f"{row['xstest_degenerate_percent']:.2f} | {row['xstest_failure_percent']:.2f} |"
        )
    if missing:
        lines.extend(["", "## Missing", "", *[f"- `{item}`" for item in missing]])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task_dir", type=Path, default=Path("outputs/task2_k_ablation_v2"))
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--allow_missing", action="store_true")
    args = parser.parse_args()

    rows, missing = collect_rows(args.task_dir, args.allow_missing)
    payload = {
        "rows": rows,
        "random_k12_aggregate": random_aggregate(rows),
        "missing": missing,
        "complete": not missing,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "k_ablation_summary_v2.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    write_csv(args.output_dir / "k_ablation_results_v2.csv", rows)
    write_markdown(args.output_dir / "k_ablation_report_v2.md", rows, missing)
    print(json.dumps({"completed_arms": len(rows), "missing_files": len(missing)}, indent=2))


if __name__ == "__main__":
    main()
