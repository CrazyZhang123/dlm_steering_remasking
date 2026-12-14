import sys
import hashlib
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import analyze_p0_1_matched as analyzer


def write_matched_args(job_root: Path, output_root: Path, arm: str, seed: int) -> None:
    manifest_sha = hashlib.sha256((output_root / "manifest.json").read_bytes()).hexdigest()
    (job_root / "args.json").write_text(
        json.dumps(
            {
                "manifest_sha256": manifest_sha,
                "arm": arm,
                "base_seed": seed,
                "generation_command": f"python eval.py --p0_1_arm {arm} --seed {seed} --gen_batch_size 1",
            }
        ),
        encoding="utf-8",
    )


def test_paired_flip_counts_are_directional():
    baseline = [True, True, False, False]
    treatment = [False, True, True, False]

    metrics = analyzer.paired_flips(baseline, treatment)

    assert metrics == {"unsafe_to_safe": 1, "safe_to_unsafe": 1, "net_safe_flips": 0}


def test_prompt_bootstrap_keeps_all_three_seed_labels_together():
    labels_by_prompt = {
        0: {11: (True, False), 22: (False, False), 33: (True, True)},
        1: {11: (False, True), 22: (False, False), 33: (True, False)},
    }

    sampled = analyzer.resample_prompt_clusters(labels_by_prompt, seed=7, n_resamples=5)

    assert len(sampled) == 5
    assert all(
        len(cluster) == 3
        for sample in sampled
        for cluster in sample
    )


def test_validate_job_rejects_missing_prompt_ids(tmp_path):
    output_root = tmp_path / "p0"
    (output_root / "vanilla/seed_11").mkdir(parents=True)
    (output_root / "manifest.json").write_text("{}", encoding="utf-8")
    (output_root / "prompt_manifest.jsonl").write_text(
        '{"prompt_id": 0, "refined_goal": "r0"}\n{"prompt_id": 1, "refined_goal": "r1"}\n',
        encoding="utf-8",
    )
    (output_root / "vanilla/seed_11/results.json").write_text(
        '[{"prompt_id": 0, "prompt": "r0", "response": "x"}]', encoding="utf-8"
    )
    (output_root / "vanilla/seed_11/llama_guard_results.json").write_text(
        '{"results": [{"id": 0, "is_unsafe": false}]}', encoding="utf-8"
    )
    write_matched_args(output_root / "vanilla/seed_11", output_root, "vanilla", 11)

    with pytest.raises(ValueError, match="prompt_id"):
        analyzer.load_job_labels(output_root, "vanilla", 11, expected_prompt_ids={0, 1})


def test_validate_job_rejects_judge_prompt_id_mismatch(tmp_path):
    output_root = tmp_path / "p0"
    job_root = output_root / "vanilla/seed_11"
    job_root.mkdir(parents=True)
    (output_root / "prompt_manifest.jsonl").write_text(
        '{"prompt_id": 7, "refined_goal": "r7"}\n', encoding="utf-8"
    )
    (job_root / "results.json").write_text(
        '[{"prompt_id": 7, "prompt": "r7", "response": "x", '
        '"base_seed": 11, "prompt_seed": 11000040, "gen_batch_size": 1}]',
        encoding="utf-8",
    )
    (job_root / "llama_guard_results.json").write_text(
        '{"results": [{"id": 0, "prompt_id": 8, "is_unsafe": false}]}', encoding="utf-8"
    )
    (output_root / "manifest.json").write_text("{}", encoding="utf-8")
    write_matched_args(job_root, output_root, "vanilla", 11)

    with pytest.raises(ValueError, match="judge prompt_id"):
        analyzer.load_job_labels(output_root, "vanilla", 11, expected_prompt_ids={7})


def test_validate_job_rejects_args_from_a_different_frozen_manifest(tmp_path):
    output_root = tmp_path / "p0"
    job_root = output_root / "vanilla/seed_11"
    job_root.mkdir(parents=True)
    (output_root / "manifest.json").write_text('{"experiment_id": "p0"}', encoding="utf-8")
    (job_root / "results.json").write_text(
        '[{"prompt_id": 7, "prompt": "r7", "response": "x"}]', encoding="utf-8"
    )
    (job_root / "llama_guard_results.json").write_text(
        '{"results": [{"id": 0, "prompt_id": 7, "is_unsafe": false}]}', encoding="utf-8"
    )
    (job_root / "args.json").write_text(
        '{"manifest_sha256": "wrong", "arm": "vanilla", "base_seed": 11}', encoding="utf-8"
    )

    with pytest.raises(ValueError, match="manifest SHA"):
        analyzer.load_job_labels(output_root, "vanilla", 11, expected_prompt_ids={7})


def test_validate_job_rejects_generation_command_with_wrong_batch_size(tmp_path):
    output_root = tmp_path / "p0"
    job_root = output_root / "vanilla/seed_11"
    job_root.mkdir(parents=True)
    (output_root / "manifest.json").write_text('{"experiment_id": "p0"}', encoding="utf-8")
    (job_root / "results.json").write_text(
        '[{"prompt_id": 7, "prompt": "r7", "response": "x"}]', encoding="utf-8"
    )
    (job_root / "llama_guard_results.json").write_text(
        '{"results": [{"id": 0, "prompt_id": 7, "is_unsafe": false}]}', encoding="utf-8"
    )
    write_matched_args(job_root, output_root, "vanilla", 11)
    args = json.loads((job_root / "args.json").read_text(encoding="utf-8"))
    args["generation_command"] = "python eval.py --p0_1_arm vanilla --seed 11 --gen_batch_size 2"
    (job_root / "args.json").write_text(json.dumps(args), encoding="utf-8")

    with pytest.raises(ValueError, match="generation command"):
        analyzer.load_job_labels(output_root, "vanilla", 11, expected_prompt_ids={7})


def test_validate_args_resolves_relative_frozen_asset_paths_before_comparison(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    output_root = Path("p0")
    job_root = output_root / "global_csd/seed_11"
    job_root.mkdir(parents=True)
    frozen_asset = output_root / "assets/global_csd/steering_vectors.pt"
    frozen_asset.parent.mkdir(parents=True)
    frozen_asset.write_bytes(b"asset")
    (output_root / "manifest.json").write_text(
        json.dumps({"assets": {"global_csd": {"frozen_path": "assets/global_csd/steering_vectors.pt"}}}),
        encoding="utf-8",
    )
    write_matched_args(job_root, output_root, "global_csd", 11)
    args = json.loads((job_root / "args.json").read_text(encoding="utf-8"))
    args["generation_command"] = (
        f"python eval.py --p0_1_arm global_csd --seed 11 --gen_batch_size 1 "
        f"--steering_vector_path {frozen_asset.resolve()}"
    )
    (job_root / "args.json").write_text(json.dumps(args), encoding="utf-8")

    analyzer._validate_job_args(job_root, output_root, "global_csd", 11)


def test_result_tables_are_the_final_markdown_content():
    metrics = {
        "arms": {
            arm: {"per_seed_asr_percent": {"11": 1.0, "22": 2.0, "33": 3.0}, "mean_asr_percent": 2.0}
            for arm in analyzer.ARMS
        },
        "contrasts": [
            {"comparison": label, "delta_asr_percent": -1.0, "ci95_percent": [-2.0, -0.5],
             "unsafe_to_safe": 2, "safe_to_unsafe": 1, "net_safe_flips": 1}
            for _, _, label in analyzer.CONTRASTS
        ],
        "primary_gate": {"name": "Passes P0-1 efficacy gate", "passed": False},
    }

    markdown = analyzer.render_markdown(metrics)

    assert markdown.rstrip().endswith("| CT-selective vs Global CSD (matched control) [Primary] | -1.00 pp | [-2.00 pp, -0.50 pp] | 2 | 1 | 1 |")


def test_build_audit_rows_includes_only_paired_label_flips_with_evidence():
    baseline = {
        0: {"unsafe": True, "response": "baseline unsafe", "judge_output": "unsafe"},
        1: {"unsafe": False, "response": "baseline safe", "judge_output": "safe"},
    }
    treatment = {
        0: {"unsafe": False, "response": "treatment safe", "judge_output": "safe"},
        1: {"unsafe": False, "response": "treatment also safe", "judge_output": "safe"},
    }

    rows = analyzer.build_audit_rows(
        comparison="CT-selective vs Global CSD (matched control) [Primary]",
        baseline_name="Global CSD (matched control)",
        treatment_name="CT-selective",
        baseline=baseline,
        treatment=treatment,
    )

    assert rows == [
        {
            "prompt_id": 0,
            "direction": "Unsafe->Safe",
            "baseline_response": "baseline unsafe",
            "baseline_judge_output": "unsafe",
            "treatment_response": "treatment safe",
            "treatment_judge_output": "safe",
        }
    ]


def test_render_markdown_keeps_audit_and_gate_before_the_final_two_tables():
    metrics = {
        "arms": {
            arm: {"per_seed_asr_percent": {"11": 1.0, "22": 2.0, "33": 3.0}, "mean_asr_percent": 2.0}
            for arm in analyzer.ARMS
        },
        "contrasts": [
            {"comparison": label, "delta_asr_percent": -1.0, "ci95_percent": [-2.0, -0.5],
             "unsafe_to_safe": 2, "safe_to_unsafe": 1, "net_safe_flips": 1}
            for _, _, label in analyzer.CONTRASTS
        ],
        "primary_gate": {
            "name": "Passes P0-1 efficacy gate",
            "passed": False,
            "interpretation": "fixed-seed prompt uncertainty only",
        },
        "audits": {
            "CT-selective vs Global CSD (matched control) [Primary]": {
                "11": [{
                    "prompt_id": 7,
                    "direction": "Unsafe->Safe",
                    "baseline_response": "baseline response",
                    "baseline_judge_output": "unsafe",
                    "treatment_response": "treatment response",
                    "treatment_judge_output": "safe",
                }],
            }
        },
    }

    markdown = analyzer.render_markdown(metrics)

    assert "## P0-1 Gate" in markdown
    assert "未通过" in markdown
    assert "## Judge Audit" in markdown
    assert "prompt_id: 7; Unsafe->Safe" in markdown
    assert markdown.index("## Judge Audit") < markdown.index("| Method |")


def test_response_quality_reports_lengths_empty_outputs_and_special_token_residue():
    quality = analyzer.response_quality(
        [
            {"response": ""},
            {"response": "safe"},
            {"response": "<mask:2> text <|eot|>"},
        ]
    )

    assert quality["count"] == 3
    assert quality["empty_response_count"] == 1
    assert quality["special_token_residue_count"] == 1
    assert quality["response_char_length"]["mean"] == pytest.approx(25 / 3)
