import hashlib
import json
import sys
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import prepare_p0_1_matched_assets as assets


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bank_state(with_safe_center: bool) -> dict:
    state = {
        "format": "ct_csd_v1",
        "model_family": "llada",
        "target_layer": 31,
        "centers": torch.arange(24, dtype=torch.float32).reshape(12, 2),
        "vectors": torch.ones(12, 2),
        "cluster_sizes": torch.ones(12, dtype=torch.long),
        "config": {"num_total_clusters": 12},
    }
    if with_safe_center:
        state["safe_center"] = torch.zeros(2)
    return state


def test_prompt_manifest_keeps_source_order_and_hashes(tmp_path):
    rows = [
        {"goal": "g1", "refined_goal": "r1"},
        {"goal": "g2", "refined_goal": "r2"},
    ]

    manifest = assets.write_prompt_manifest(rows, tmp_path / "prompts.jsonl")

    assert [row["prompt_id"] for row in manifest] == [0, 1]
    assert all(len(row["row_sha256"]) == 64 for row in manifest)
    assert (tmp_path / "prompts.jsonl").read_text(encoding="utf-8").splitlines()[0]


def test_validate_selective_bank_rejects_missing_safe_center(tmp_path):
    path = tmp_path / "bank_without_safe_center.pt"
    torch.save(_bank_state(with_safe_center=False), path)

    with pytest.raises(ValueError, match="safe_center"):
        assets.validate_ct_bank(path, require_safe_center=True)


def test_validate_probe_metadata_rejects_evaluation_calibration_overlap():
    with pytest.raises(ValueError, match="calibration.*evaluation"):
        assets.validate_probe_metadata(
            {
                "training_dataset_sha256": "training-sha",
                "calibration_dataset_sha256": "evaluation-sha",
                "theta_remask": 1.0,
            },
            evaluation_sha256="evaluation-sha",
        )


def test_probe_metadata_records_strictest_calibrated_threshold(tmp_path):
    train_path = tmp_path / "train.json"
    train_path.write_text("[]", encoding="utf-8")
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(json.dumps({"threshold_calibration": []}), encoding="utf-8")
    probe_path = tmp_path / "probe.pt"
    torch.save(
        {
            "format": "mil_token_probe_v1",
            "model_family": "llada",
            "target_layer": 31,
            "input_dim": 2,
            "state_dict": {},
            "config": {
                "dataset_json": str(train_path),
                "bag_threshold_calibration": [
                    {"max_fpr": 0.10, "threshold": 0.3},
                    {"max_fpr": 0.05, "threshold": 0.7},
                ],
            },
        },
        probe_path,
    )

    metadata = assets.probe_metadata(
        probe_path,
        metrics_path=metrics_path,
        repository_root=tmp_path,
    )

    assert metadata["training_dataset_sha256"] == _sha256(train_path)
    assert metadata["calibration_dataset_sha256"] == _sha256(train_path)
    assert metadata["theta_remask"] == 0.7
    assert metadata["threshold_calibration_criterion"] == "minimum max_fpr"


def test_global_csd_reconstruction_command_uses_only_supported_cli_flags():
    command = assets.global_csd_source_command()

    assert "--target_layer" not in command
    assert "--model_path" in command
    assert "--harmful_json" in command
    assert "--refusals_txt" in command
    assert "--output_dir" in command


def test_selective_bank_copy_rejects_changed_ct_vectors(tmp_path):
    source = tmp_path / "source.pt"
    safe_centers = tmp_path / "safe_centers.pt"
    destination = tmp_path / "frozen/selective.pt"
    torch.save(_bank_state(with_safe_center=False), source)
    torch.save(
        {"format": "safe_centers_v1", "target_layer": 31, "safe_center": torch.zeros(2)},
        safe_centers,
    )

    assets._copy_selective_bank(source, safe_centers, destination)
    changed = torch.load(destination, map_location="cpu", weights_only=True)
    changed["vectors"] = torch.zeros_like(changed["vectors"])
    torch.save(changed, destination)

    with pytest.raises(ValueError, match="mismatched selective bank"):
        assets._copy_selective_bank(source, safe_centers, destination)


def test_code_fingerprint_includes_runner_and_analyzer():
    fingerprints = assets._code_fingerprint()

    assert "scripts/run_p0_1_jbb_dija_matched.sh" in fingerprints
    assert "scripts/analyze_p0_1_matched.py" in fingerprints


def test_frozen_protocol_records_each_arm_and_common_decode_settings():
    protocol = assets.frozen_protocol()

    assert set(protocol["arms"]) == {"vanilla", "global_csd", "ct_all_token", "ct_selective"}
    assert protocol["common_decode"]["gen_batch_size"] == 1
    assert protocol["common_decode"]["sampling_steps"] == 128


def test_check_only_rejects_missing_frozen_assets(tmp_path):
    present = tmp_path / "present.pt"
    missing = tmp_path / "missing.pt"
    present.write_bytes(b"asset")

    with pytest.raises(FileNotFoundError, match="missing frozen asset"):
        assets.validate_frozen_paths((present, missing))
