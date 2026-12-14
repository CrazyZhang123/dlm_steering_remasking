from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONTROLLER = ROOT / "scripts/monitor_p0_1_tmux.sh"


def test_p0_controller_uses_tmux_and_thirty_minute_checks():
    source = CONTROLLER.read_text(encoding="utf-8")

    assert "sleep 1800" in source
    assert "tmux new-session" in source
    assert "p0_1_xgpu_vanilla_gpu0" in source
    assert "p0_1_formal_seed" in source
    assert "docs/weekly/p0_1_jbb_dija_matched_progress.md" in source
    assert "write_progress_note" in source
    assert "elapsed.total_seconds() < 1800" in source
    assert source.count('write_progress_note "') == 3
    assert "seed33_started" not in source
    assert 'if ! group_complete 33; then' in source
    assert "nohup" not in source


def test_p0_controller_serializes_seed_groups_when_cross_gpu_smoke_differs():
    source = CONTROLLER.read_text(encoding="utf-8")

    assert 'if [[ "${formal_gpu0}" == "${formal_gpu1}" ]]; then' in source
    assert 'start_group "${formal_gpu0}" 11' in source
    assert 'if group_complete 11 && ! group_complete 22; then' in source


def test_p0_controller_freezes_cross_gpu_smoke_inputs_before_launching_runner():
    source = CONTROLLER.read_text(encoding="utf-8")

    assert 'prepare_cross_assets' in source
    assert 'ASSET_PREPARER="${ROOT}/scripts/prepare_p0_1_matched_assets.py"' in source
    assert '"${PY}" "${ASSET_PREPARER}" --output_root "${cross_root}"' in source
