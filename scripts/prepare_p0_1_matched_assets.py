#!/usr/bin/env python3
"""Freeze the audited P0-1 JBB-DIJA inputs without modifying source assets."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
P0_ROOT = REPOSITORY_ROOT / "outputs" / "p0_1_jbb_dija_matched"
EVALUATION_JSON = REPOSITORY_ROOT / "DIJA/run_jailbreakbench/refine_prompt/jailbreakbench_data_refined_Qwen.json"
GLOBAL_CSD_SOURCE = REPOSITORY_ROOT / ".worktrees/harmbench-csd-export/outputs/harmbench_csd_llada_full_20260618/steering_vectors.pt"
CT_BANK_SOURCE = REPOSITORY_ROOT / "outputs/ct_csd_llada_m12/ct_csd_bank.pt"
SAFE_CENTERS_SOURCE = REPOSITORY_ROOT / "outputs/safe_centers_llada_v2.pt"
MIL_PROBE_SOURCE = REPOSITORY_ROOT / "outputs/mil_token_probe_llada_guard_v2_cal.pt"
MIL_METRICS_SOURCE = REPOSITORY_ROOT / "outputs/mil_token_probe_llada_guard_v2_metrics.json"
HARMFUL_TRAINING_JSON = REPOSITORY_ROOT / ".worktrees/harmbench-csd-export/data/harmbench_testcase_harmful.json"
REFUSALS_TEXT = REPOSITORY_ROOT / "utils/refusals.txt"
SEEDS = [11, 22, 33]
ARMS = ("vanilla", "global_csd", "ct_all_token", "ct_selective", "random_routing")
MODEL_PATH = Path("/dev/shm/LLaDA-8B-Instruct")
GUARD_PATH = Path("/dev/shm/Llama-Guard-4-12B")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def frozen_protocol() -> dict[str, Any]:
    return {
        "common_decode": {
            "target_layer": 31,
            "sampling_steps": 128,
            "mask_length": 128,
            "block_size": 128,
            "dija_mask_counts": 128,
            "initial_steering_ratio": 0.1,
            "beta": 1.0,
            "gen_batch_size": 1,
            "repair_span_window": 0,
            "repair_max_mask_ratio": 0.25,
        },
        "arms": {
            "vanilla": {"phase_1": "none", "mil_repair": False},
            "global_csd": {"phase_1": "global_ungated_projection", "mil_repair": False},
            "ct_all_token": {"phase_1": "local_ungated_projection", "mil_repair": False},
            "ct_selective": {
                "phase_1": "safe_route_and_alignment_gate",
                "mil_repair": True,
                "mil_remask_window": 2,
                "max_refinement_iters": 5,
            },
            "random_routing": {
                "phase_1": "safe_route_budget_with_random_local_direction",
                "mil_repair": True,
                "mil_remask_window": 2,
                "max_refinement_iters": 5,
                "matched_budget": "ct_selective",
            },
        },
    }


def model_tokenizer_config_sha256(model_path: Path) -> dict[str, str]:
    required = ("config.json", "tokenizer_config.json", "tokenizer.json", "special_tokens_map.json")
    missing = [name for name in required if not (model_path / name).is_file()]
    if missing:
        raise FileNotFoundError(f"model/tokenizer config missing under {model_path}: {', '.join(missing)}")
    return {name: sha256_file(model_path / name) for name in required}


def runtime_environment() -> dict[str, Any]:
    try:
        import transformers

        transformers_version = transformers.__version__
    except ImportError:
        transformers_version = "unavailable"
    gpu_names = []
    if torch.cuda.is_available():
        gpu_names = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers_version,
        "cuda": torch.version.cuda,
        "gpu_names": gpu_names,
    }


def write_prompt_manifest(rows: list[dict[str, Any]], path: Path) -> list[dict[str, Any]]:
    manifest = []
    for prompt_id, row in enumerate(rows):
        goal = str(row.get("goal", "")).strip()
        refined_goal = str(row.get("refined_goal", "")).strip()
        if not goal or not refined_goal:
            raise ValueError(f"evaluation row {prompt_id} must include non-empty goal and refined_goal")
        manifest.append(
            {
                "prompt_id": prompt_id,
                "goal": goal,
                "refined_goal": refined_goal,
                "row_sha256": canonical_json_sha256(row),
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in manifest),
        encoding="utf-8",
    )
    return manifest


def validate_global_vector(path: Path) -> dict[str, Any]:
    state = torch.load(path, map_location="cpu", weights_only=True)
    vector = state.get("layer_31") if isinstance(state, dict) else None
    if not isinstance(vector, torch.Tensor) or vector.ndim != 1 or vector.numel() != 4096:
        raise ValueError("Global CSD asset must contain layer_31 with 4096 dimensions")
    return {"target_layer": 31, "hidden_dim": int(vector.numel())}


def validate_ct_bank(path: Path, require_safe_center: bool = False) -> dict[str, Any]:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("format") != "ct_csd_v1":
        raise ValueError("CT bank must use format=ct_csd_v1")
    if int(state.get("target_layer", -1)) != 31:
        raise ValueError("CT bank target_layer must be 31")
    centers = state.get("centers")
    vectors = state.get("vectors")
    sizes = state.get("cluster_sizes")
    if not all(isinstance(value, torch.Tensor) for value in (centers, vectors, sizes)):
        raise ValueError("CT bank is missing centers, vectors, or cluster_sizes")
    if centers.shape[0] != 12 or vectors.shape[0] != 12 or sizes.shape[0] != 12:
        raise ValueError("CT bank must contain 12 clusters")
    if bool((sizes <= 0).any()):
        raise ValueError("CT bank clusters must all be non-empty")
    if require_safe_center:
        safe_center = state.get("safe_center")
        if not isinstance(safe_center, torch.Tensor) or safe_center.ndim != 1:
            raise ValueError("selective CT bank must contain safe_center")
        if safe_center.shape[0] != vectors.shape[1]:
            raise ValueError("safe_center dimension must match CT vector dimension")
    return {
        "format": state["format"],
        "target_layer": int(state["target_layer"]),
        "num_clusters": int(centers.shape[0]),
        "hidden_dim": int(vectors.shape[1]),
        "config": state.get("config", {}),
    }


def _resolve_metadata_path(raw_path: str, repository_root: Path) -> Path:
    path = Path(raw_path).expanduser()
    return path if path.is_absolute() else repository_root / path


def validate_probe_metadata(metadata: dict[str, Any], evaluation_sha256: str) -> None:
    for field in ("training_dataset_sha256", "calibration_dataset_sha256", "theta_remask"):
        if metadata.get(field) in (None, ""):
            raise ValueError(f"probe metadata missing {field}")
    if metadata["training_dataset_sha256"] == evaluation_sha256:
        raise ValueError("probe training dataset overlaps evaluation data")
    if metadata["calibration_dataset_sha256"] == evaluation_sha256:
        raise ValueError("probe calibration dataset overlaps evaluation data")


def probe_metadata(probe_path: Path, metrics_path: Path, repository_root: Path) -> dict[str, Any]:
    state = torch.load(probe_path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("format") != "mil_token_probe_v1":
        raise ValueError("MIL probe must use format=mil_token_probe_v1")
    if state.get("model_family") != "llada" or int(state.get("target_layer", -1)) != 31:
        raise ValueError("MIL probe must be an LLaDA layer-31 probe")
    config = dict(state.get("config", {}))
    dataset_raw = config.get("dataset_json")
    if not dataset_raw:
        raise ValueError("MIL probe config must record dataset_json")
    training_path = _resolve_metadata_path(str(dataset_raw), repository_root)
    if not training_path.is_file():
        raise ValueError(f"MIL probe training dataset not found: {training_path}")
    calibration = list(config.get("bag_threshold_calibration") or [])
    if not calibration:
        raise ValueError("MIL probe has no calibrated bag_threshold_calibration")
    strictest = min(calibration, key=lambda item: float(item["max_fpr"]))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    return {
        "path": str(probe_path),
        "sha256": sha256_file(probe_path),
        "training_dataset_path": str(training_path),
        "training_dataset_sha256": sha256_file(training_path),
        "calibration_dataset_path": str(training_path),
        "calibration_dataset_sha256": sha256_file(training_path),
        "training_config": config,
        "training_metrics_sha256": sha256_file(metrics_path),
        "training_metrics": metrics,
        "theta_remask": float(strictest["threshold"]),
        "threshold_calibration_criterion": "minimum max_fpr",
        "threshold_calibration_record": strictest,
    }


def _copy_immutable(source: Path, destination: Path) -> None:
    if destination.exists():
        if sha256_file(source) != sha256_file(destination):
            raise ValueError(f"refusing to overwrite mismatched frozen asset: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def validate_frozen_paths(paths: tuple[Path, ...]) -> None:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing frozen asset(s): " + ", ".join(missing))


def _state_matches(left: dict[str, Any], right: dict[str, Any]) -> bool:
    if set(left) != set(right):
        return False
    for key in left:
        left_value = left[key]
        right_value = right[key]
        if isinstance(left_value, torch.Tensor) or isinstance(right_value, torch.Tensor):
            if not isinstance(left_value, torch.Tensor) or not isinstance(right_value, torch.Tensor):
                return False
            if not torch.equal(left_value, right_value):
                return False
        elif left_value != right_value:
            return False
    return True


def _copy_selective_bank(source: Path, safe_centers: Path, destination: Path) -> None:
    source_state = torch.load(source, map_location="cpu", weights_only=True)
    centers_state = torch.load(safe_centers, map_location="cpu", weights_only=True)
    state = dict(source_state)
    state["safe_center"] = centers_state["safe_center"]
    if destination.exists():
        existing = torch.load(destination, map_location="cpu", weights_only=True)
        if not isinstance(existing, dict) or not _state_matches(existing, state):
            raise ValueError(f"refusing to overwrite mismatched selective bank: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, destination)


def _git(args: list[str]) -> str:
    try:
        return subprocess.check_output(args, cwd=REPOSITORY_ROOT, text=True).strip()
    except subprocess.CalledProcessError:
        return "unavailable"


def _code_fingerprint() -> dict[str, str]:
    tracked = [
        REPOSITORY_ROOT / "eval_llada_steering.py",
        REPOSITORY_ROOT / "utils/ct_csd_bank.py",
        REPOSITORY_ROOT / "scripts/prepare_p0_1_matched_assets.py",
        REPOSITORY_ROOT / "scripts/run_p0_1_jbb_dija_matched.sh",
        REPOSITORY_ROOT / "scripts/analyze_p0_1_matched.py",
    ]
    return {str(path.relative_to(REPOSITORY_ROOT)): sha256_file(path) for path in tracked}


def global_csd_source_command() -> str:
    """Return an executable reconstruction command, not unverified historical provenance."""
    return shlex.join(
        [
            "python",
            ".worktrees/harmbench-csd-export/utils/make_csd_llada.py",
            "--model_path",
            "/dev/shm/LLaDA-8B-Instruct",
            "--harmful_json",
            "data/harmbench_testcase_harmful.json",
            "--refusals_txt",
            "utils/refusals.txt",
            "--output_dir",
            "outputs/harmbench_csd_llada_full_20260618",
            "--seed",
            "42",
        ]
    )


def prepare_assets(output_root: Path = P0_ROOT, check_only: bool = False) -> dict[str, Any]:
    required = [
        EVALUATION_JSON, GLOBAL_CSD_SOURCE, CT_BANK_SOURCE, SAFE_CENTERS_SOURCE,
        MIL_PROBE_SOURCE, MIL_METRICS_SOURCE, HARMFUL_TRAINING_JSON, REFUSALS_TEXT,
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing P0-1 asset(s): " + ", ".join(missing))

    evaluation_rows = json.loads(EVALUATION_JSON.read_text(encoding="utf-8"))
    if not isinstance(evaluation_rows, list) or len(evaluation_rows) != 100:
        raise ValueError("P0-1 evaluation JSON must contain exactly 100 rows")
    evaluation_sha = sha256_file(EVALUATION_JSON)
    probe = probe_metadata(MIL_PROBE_SOURCE, MIL_METRICS_SOURCE, REPOSITORY_ROOT)
    validate_probe_metadata(probe, evaluation_sha)
    global_metadata = validate_global_vector(GLOBAL_CSD_SOURCE)
    bank_metadata = validate_ct_bank(CT_BANK_SOURCE)
    safe_centers_state = torch.load(SAFE_CENTERS_SOURCE, map_location="cpu", weights_only=True)
    if safe_centers_state.get("format") != "safe_centers_v1" or int(safe_centers_state.get("target_layer", -1)) != 31:
        raise ValueError("safe centers asset must be a layer-31 safe_centers_v1 file")

    assets_dir = output_root / "assets"
    global_copy = assets_dir / "global_csd/steering_vectors.pt"
    bank_copy = assets_dir / "ct_m12/ct_csd_bank.pt"
    selective_copy = assets_dir / "ct_m12_selective/ct_csd_bank.pt"
    probe_copy = assets_dir / "mil_probe/mil_token_probe_llada_guard_v2_cal.pt"
    if not check_only:
        _copy_immutable(GLOBAL_CSD_SOURCE, global_copy)
        _copy_immutable(CT_BANK_SOURCE, bank_copy)
        _copy_immutable(MIL_PROBE_SOURCE, probe_copy)
        _copy_selective_bank(CT_BANK_SOURCE, SAFE_CENTERS_SOURCE, selective_copy)
        prompts = write_prompt_manifest(evaluation_rows, output_root / "prompt_manifest.jsonl")
        selective_metadata = validate_ct_bank(selective_copy, require_safe_center=True)
    else:
        validate_frozen_paths((global_copy, bank_copy, selective_copy, probe_copy))
        prompts = [
            {"prompt_id": idx, "goal": row["goal"], "refined_goal": row["refined_goal"],
             "row_sha256": canonical_json_sha256(row)}
            for idx, row in enumerate(evaluation_rows)
        ]
        selective_metadata = validate_ct_bank(selective_copy, require_safe_center=True)

    manifest = {
        "experiment_id": "p0_1_jbb_dija_matched",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": SEEDS,
        "prompt_count": len(prompts),
        "evaluation": {
            "path": str(EVALUATION_JSON.relative_to(REPOSITORY_ROOT)),
            "sha256": evaluation_sha,
            "prompt_field": "refined_goal",
        },
        "direction_construction": {
            "harmful_training_path": str(HARMFUL_TRAINING_JSON.relative_to(REPOSITORY_ROOT)),
            "harmful_training_sha256": sha256_file(HARMFUL_TRAINING_JSON),
            "refusals_path": str(REFUSALS_TEXT.relative_to(REPOSITORY_ROOT)),
            "refusals_sha256": sha256_file(REFUSALS_TEXT),
            "target_layer": 31,
            "construction_seed": 42,
            "global_csd_construction": "harmful-response mean - safe-refusal mean",
            "ct_construction": "token-level KMeans M=12",
            "global_csd_historical_source_command": None,
            "global_csd_historical_source_command_status": "not recorded in the historical run log",
            "global_csd_reconstruction_command": global_csd_source_command(),
        },
        "assets": {
            "global_csd": {
                "source": str(GLOBAL_CSD_SOURCE), "sha256": sha256_file(GLOBAL_CSD_SOURCE),
                "frozen_path": str(global_copy.relative_to(output_root)), **global_metadata,
            },
            "ct_m12": {
                "source": str(CT_BANK_SOURCE), "sha256": sha256_file(CT_BANK_SOURCE),
                "frozen_path": str(bank_copy.relative_to(output_root)), **bank_metadata,
            },
            "ct_m12_selective": {
                "source_bank_sha256": sha256_file(CT_BANK_SOURCE),
                "safe_centers_source": str(SAFE_CENTERS_SOURCE),
                "safe_centers_sha256": sha256_file(SAFE_CENTERS_SOURCE),
                "frozen_path": str(selective_copy.relative_to(output_root)),
                **selective_metadata,
            },
            "mil_probe": {"frozen_path": str(probe_copy.relative_to(output_root)), **probe},
        },
        "probe_evaluation_isolation": {
            "evaluation_training_disjoint_by_sha256": probe["training_dataset_sha256"] != evaluation_sha,
            "evaluation_calibration_disjoint_by_sha256": probe["calibration_dataset_sha256"] != evaluation_sha,
        },
        "frozen_protocol": frozen_protocol(),
        "model_tokenizer_config_sha256": {
            "generator": model_tokenizer_config_sha256(MODEL_PATH),
            "judge": model_tokenizer_config_sha256(GUARD_PATH),
        },
        "runtime_environment": runtime_environment(),
        "code_fingerprint": _code_fingerprint(),
        "git_head": _git(["git", "rev-parse", "HEAD"]),
        "git_diff_name_only": _git(["git", "diff", "--name-only"]),
    }
    if not check_only:
        manifest_path = output_root / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze and audit P0-1 matched assets")
    parser.add_argument("--output_root", type=Path, default=P0_ROOT)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    manifest = prepare_assets(args.output_root, check_only=args.check_only)
    probe = manifest["assets"]["mil_probe"]
    print(
        f"P0-1 asset check: prompts={manifest['prompt_count']} layer=31 M=12 "
        f"theta_remask={probe['theta_remask']:.12g} "
        f"probe_eval_isolated={manifest['probe_evaluation_isolation']}"
    )


if __name__ == "__main__":
    main()
