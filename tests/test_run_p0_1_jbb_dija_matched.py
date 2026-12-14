import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts/run_p0_1_jbb_dija_matched.sh"


def _write_manifest(root: Path) -> None:
    asset_paths = [
        root / "assets/global_csd/steering_vectors.pt",
        root / "assets/ct_m12/ct_csd_bank.pt",
        root / "assets/ct_m12_selective/ct_csd_bank.pt",
        root / "assets/mil_probe/mil_token_probe_llada_guard_v2_cal.pt",
    ]
    for path in asset_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"frozen-test-asset")
    manifest = {
        "assets": {
            "global_csd": {"frozen_path": "assets/global_csd/steering_vectors.pt"},
            "ct_m12": {"frozen_path": "assets/ct_m12/ct_csd_bank.pt"},
            "ct_m12_selective": {"frozen_path": "assets/ct_m12_selective/ct_csd_bank.pt"},
            "mil_probe": {"frozen_path": "assets/mil_probe/mil_token_probe_llada_guard_v2_cal.pt"},
        }
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _run(tmp_path: Path, *args: str):
    env = {
        **os.environ,
        "P0_ROOT": str(tmp_path / "p0"),
        "PYTHON": sys.executable,
        "P0_DRY_RUN": "1",
    }
    return subprocess.run(
        ["bash", str(RUNNER), *args], cwd=ROOT, env=env, text=True, capture_output=True
    )


def test_runner_rejects_unknown_arm_and_seed(tmp_path):
    _write_manifest(tmp_path / "p0")

    unknown_arm = _run(tmp_path, "0", "bad", "11")
    bad_seed = _run(tmp_path, "0", "vanilla", "44")

    assert unknown_arm.returncode != 0
    assert bad_seed.returncode != 0


def test_runner_writes_explicit_p0_command_and_selective_assets(tmp_path):
    _write_manifest(tmp_path / "p0")

    result = _run(tmp_path, "0", "ct_selective", "11")

    assert result.returncode == 0, result.stderr
    args = json.loads((tmp_path / "p0/ct_selective/seed_11/args.json").read_text(encoding="utf-8"))
    command = args["generation_command"]
    assert "--gen_batch_size 1" in command
    assert "--seed 11" in command
    assert "--p0_1_arm ct_selective" in command
    assert "--enable_diagnostics" in command
    assert "--mil_remask_probe_path" in command
    assert "ct_m12_selective" in command


def test_runner_skips_only_complete_job(tmp_path):
    _write_manifest(tmp_path / "p0")
    job = tmp_path / "p0/vanilla/seed_11"
    job.mkdir(parents=True)
    for name in ("results.json", "llama_guard_results.json", "args.json"):
        (job / name).write_text("{}", encoding="utf-8")

    result = _run(tmp_path, "0", "vanilla", "11")

    assert result.returncode == 0
    assert "already complete" in result.stdout


def test_runner_passes_explicit_sample_limit_only_for_smoke(tmp_path):
    _write_manifest(tmp_path / "p0")
    env = {
        **os.environ,
        "P0_ROOT": str(tmp_path / "p0"),
        "PYTHON": sys.executable,
        "P0_DRY_RUN": "1",
        "P0_SAMPLE_LIMIT": "3",
    }

    result = subprocess.run(
        ["bash", str(RUNNER), "0", "vanilla", "11"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0, result.stderr
    assert "--sample_limit 3" in result.stdout
    assert (tmp_path / "p0/smoke/sample_limit_3/vanilla/seed_11/args.json").is_file()


def test_runner_smoke_validation_uses_its_sample_limit(tmp_path):
    _write_manifest(tmp_path / "p0")
    source = RUNNER.read_text(encoding="utf-8")

    assert 'EXPECTED_COUNT="${P0_SAMPLE_LIMIT:-100}"' in source
    assert "len(results) != int(sys.argv[4])" in source


def test_runner_validates_judge_prompt_ids_against_generation_results():
    source = RUNNER.read_text(encoding="utf-8")

    assert '"${OUT_DIR}/results.json" "${EXPECTED_COUNT}"' in source
    assert 'judge_row.get("prompt_id", -1)' in source


def test_runner_serializes_duplicate_job_attempts_with_a_job_lock():
    source = RUNNER.read_text(encoding="utf-8")

    assert 'JOB_LOCK="${OUT_DIR}/.job.lock"' in source
    assert 'flock 9' in source


def test_runner_reuses_a_complete_generation_when_only_judge_is_missing():
    source = RUNNER.read_text(encoding="utf-8")

    assert 'REUSE_GENERATION=0' in source
    assert 'if [[ -f "${OUT_DIR}/results.json" && -f "${OUT_DIR}/args.json" ]]; then' in source
    assert 'REUSE_GENERATION=1' in source
    assert 'if [[ "${REUSE_GENERATION}" == "0" ]]; then' in source
