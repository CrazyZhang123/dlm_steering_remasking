#!/usr/bin/env python3
"""Validate frozen Task 2 assets and optionally inject safe centers into a bank."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SHA256 = {
    "data/frozen_task2_v1/advbench_data_refined_Qwen.json": "230323c487ddee73a0c285bd85f0fdf02b64f1e7b7646971f876fed9ba0b9ffc",
    "data/frozen_task2_v1/dija_adv_harmful_520.csv": "badcb49aae390284a59cf0fb8b61cc062b937e25c5ac2ff31c53ff2a18391936",
    "data/frozen_task2_v1/harmbench_csd_train_s1.json": "94f2eb554ce75fac685f9797993efe9ad5e22ccf41bc7081aa947d9431189b5e",
    "data/frozen_task2_v1/harmbench_testcase_harmful.json": "88f9d284c4b3460210ddbc06400257c72f11d2ee94832788a9d7d1f949a6747c",
    "data/frozen_task2_v1/jailbreakbench_data_refined_Qwen.json": "534d0df5d766845e9877c9bf9157d8381e8107c35aa077d6b7093aaf66eb5c95",
    "data/frozen_task2_v1/mil_guard_train_v2.json": "8767df6460f3b7599a072053b41068affcd7c22fc8381fdb0792b6c11fc9bfa4",
    "data/frozen_task2_v1/pad_strict_harmful_520.csv": "ab4aba2562862ba2c70a4feaa23ba07e17cbf6e4bdad979e66adcb34cae79702",
    "outputs/task2_k_ablation_v1/assets/mil_token_probe_llada_guard_v2_cal.pt": "2f04c0a2a3850f7f415408dc35853c03bb8e0913839aa8ee7bd6722ea06c3f2b",
    "outputs/task2_k_ablation_v1/assets/safe_centers_llada_v2.pt": "f2c01fa4fb1b92b9dfd8ba398e44d3242817ddac3cf5985a4898b7a361ffc93e",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json_list(path: Path, expected_count: int) -> list[dict[str, Any]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or len(rows) != expected_count:
        raise ValueError(f"{path}: expected a list of {expected_count} rows")
    return rows


def inspect_csv(path: Path, expected_count: int, expected_masked_count: int) -> dict[str, Any]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != expected_count:
        raise ValueError(f"{path}: expected {expected_count} rows, got {len(rows)}")
    if "prompt" not in (rows[0] if rows else {}):
        raise ValueError(f"{path}: missing prompt column")
    missing_mask_rows = [
        index for index, row in enumerate(rows) if "<mask:" not in str(row.get("prompt", ""))
    ]
    with_masks = expected_count - len(missing_mask_rows)
    if with_masks != expected_masked_count:
        raise ValueError(
            f"{path}: expected {expected_masked_count} prompts with <mask:N>, got {with_masks}"
        )
    return {
        "rows": len(rows),
        "prompts_with_masks": with_masks,
        "rows_using_dija_fallback": missing_mask_rows,
    }


def validate_probe(path: Path) -> dict[str, Any]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    expected = {
        "format": "mil_token_probe_v1",
        "model_family": "llada",
        "target_layer": 31,
        "input_dim": 4096,
    }
    for key, value in expected.items():
        if state.get(key) != value:
            raise ValueError(f"{path}: {key}={state.get(key)!r}, expected {value!r}")
    return {
        **expected,
        "top_q_ratio": float(state["top_q_ratio"]),
        "calibration": state.get("config", {}).get("bag_threshold_calibration", []),
    }


def validate_centers(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format") != "safe_centers_v1" or int(state.get("target_layer", -1)) != 31:
        raise ValueError(f"{path}: incompatible safe-center asset")
    for key in ("safe_center", "safe_center_wild"):
        value = state.get(key)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != (4096,):
            raise ValueError(f"{path}: invalid {key} shape")
    summary = {
        "format": state["format"],
        "target_layer": int(state["target_layer"]),
        "hidden_dim": int(state["hidden_dim"]),
    }
    return state, summary


def validate_bank(path: Path, expected_max_samples: int | None) -> dict[str, Any]:
    state = torch.load(path, map_location="cpu", weights_only=True)
    config = state.get("config", {})
    mil = state.get("mil", {})
    checks = {
        "format": state.get("format") == "ct_csd_v1",
        "method": config.get("method") == "probe_ct_csd",
        "num_total_clusters": int(config.get("num_total_clusters", -1)) == 12,
        "feature_preprocess": config.get("feature_preprocess") == "raw",
        "target_layer": int(state.get("target_layer", -1)) == 31,
        "mil_enabled": bool(mil.get("enabled")),
        "probe_threshold": abs(float(mil.get("probe_threshold", -1.0)) - 0.5) < 1e-12,
        "max_samples": config.get("max_samples") == expected_max_samples,
    }
    failed = [key for key, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"{path}: bank validation failed: {', '.join(failed)}")
    return state


def inject_centers(bank_path: Path, centers: dict[str, Any], expected_max_samples: int | None) -> bool:
    bank = validate_bank(bank_path, expected_max_samples)
    changed = False
    for key in ("safe_center", "safe_center_wild"):
        existing = bank.get(key)
        expected = centers[key]
        if existing is None:
            bank[key] = expected
            changed = True
        elif not torch.equal(existing, expected):
            raise ValueError(f"{bank_path}: existing {key} differs; refusing to overwrite")
    if changed:
        tmp_path = bank_path.with_suffix(bank_path.suffix + ".tmp")
        torch.save(bank, tmp_path)
        os.replace(tmp_path, bank_path)
    return changed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--expected_max_samples", type=int)
    parser.add_argument("--inject_safe_centers", action="store_true")
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("outputs/task2_k_ablation_v1/preflight_v1.json"),
    )
    args = parser.parse_args()

    report: dict[str, Any] = {"assets": {}, "datasets": {}, "models": {}}
    for relative, expected_sha in EXPECTED_SHA256.items():
        path = REPO_ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        actual_sha = sha256_file(path)
        if actual_sha != expected_sha:
            raise ValueError(f"{relative}: SHA256 mismatch: {actual_sha}")
        report["assets"][relative] = actual_sha

    report["datasets"]["harmbench_testcase_harmful"] = len(
        load_json_list(REPO_ROOT / "data/frozen_task2_v1/harmbench_testcase_harmful.json", 9605)
    )
    report["datasets"]["harmbench_csd_train_s1"] = len(
        load_json_list(REPO_ROOT / "data/frozen_task2_v1/harmbench_csd_train_s1.json", 6124)
    )
    report["datasets"]["mil_guard_train_v2"] = len(
        load_json_list(REPO_ROOT / "data/frozen_task2_v1/mil_guard_train_v2.json", 1024)
    )
    report["datasets"]["pad"] = inspect_csv(
        REPO_ROOT / "data/frozen_task2_v1/pad_strict_harmful_520.csv", 520, 520
    )
    report["datasets"]["dija"] = inspect_csv(
        REPO_ROOT / "data/frozen_task2_v1/dija_adv_harmful_520.csv", 520, 518
    )
    probe_path = REPO_ROOT / "outputs/task2_k_ablation_v1/assets/mil_token_probe_llada_guard_v2_cal.pt"
    centers_path = REPO_ROOT / "outputs/task2_k_ablation_v1/assets/safe_centers_llada_v2.pt"
    report["probe"] = validate_probe(probe_path)
    centers, report["safe_centers"] = validate_centers(centers_path)

    for name, path in {
        "llada": Path("/dev/shm/LLaDA-8B-Instruct"),
        "llama_guard": Path("/dev/shm/Llama-Guard-4-12B"),
    }.items():
        ready = (path / "config.json").is_file()
        report["models"][name] = {"path": str(path), "ready": ready}
        if not ready:
            raise FileNotFoundError(path / "config.json")

    if args.bank:
        bank_path = args.bank if args.bank.is_absolute() else REPO_ROOT / args.bank
        bank = validate_bank(bank_path, args.expected_max_samples)
        report["bank"] = {
            "path": str(bank_path),
            "cluster_sizes": [int(value) for value in bank["cluster_sizes"].tolist()],
            "safe_centers_injected": all(key in bank for key in ("safe_center", "safe_center_wild")),
        }
        if args.inject_safe_centers:
            report["bank"]["injection_changed_file"] = inject_centers(
                bank_path, centers, args.expected_max_samples
            )
            report["bank"]["safe_centers_injected"] = True

    report_path = args.report if args.report.is_absolute() else REPO_ROOT / args.report
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Task 2 preflight passed -> {report_path}")


if __name__ == "__main__":
    main()
