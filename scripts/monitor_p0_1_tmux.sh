#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
P0_ROOT="${P0_ROOT:-${ROOT}/outputs/p0_1_jbb_dija_matched}"
PY="${PYTHON:-/root/miniconda3/bin/python}"
RUNNER="${ROOT}/scripts/run_p0_1_jbb_dija_matched.sh"
ASSET_PREPARER="${ROOT}/scripts/prepare_p0_1_matched_assets.py"
LOG="${P0_ROOT}/tmux_controller.log"
PROGRESS_LOG="${ROOT}/docs/weekly/p0_1_jbb_dija_matched_progress.md"
ARMS=(vanilla global_csd ct_all_token ct_selective)

mkdir -p "${P0_ROOT}"

log() {
  printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" | tee -a "${LOG}"
}

write_progress_note() {
  "${PY}" - "${PROGRESS_LOG}" "${P0_ROOT}" "$1" <<'PY'
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

progress_path = Path(sys.argv[1])
output_root = Path(sys.argv[2])
next_step = sys.argv[3]
arms = ("vanilla", "global_csd", "ct_all_token", "ct_selective")
seeds = (11, 22, 33)
completed = 0
for seed in seeds:
    for arm in arms:
        root = output_root / arm / f"seed_{seed}"
        if all((root / name).is_file() and (root / name).stat().st_size > 0 for name in (
            "args.json", "results.json", "llama_guard_results.json"
        )):
            completed += 1

def command_output(args):
    try:
        return subprocess.run(args, text=True, capture_output=True, check=False).stdout.strip()
    except OSError:
        return ""

active = []
for session in command_output(["tmux", "list-sessions", "-F", "#S"]).splitlines():
    if not session.startswith("p0_1_formal_seed"):
        continue
    pane = command_output(["tmux", "capture-pane", "-p", "-t", f"{session}:0.0", "-S", "-30"])
    matches = re.findall(r"\[p0-1\] (?:generation|judge) ([a-z_]+)/seed_(\d+)", pane)
    active.append(f"{session}（{matches[-1][0]}/seed_{matches[-1][1]}）" if matches else f"{session}（运行中）")

gpu = command_output([
    "nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"
])
gpu_summary = "；".join(line.strip() for line in gpu.splitlines()) or "GPU 状态暂不可读"
running = "；".join(active) if active else "当前没有正式生成会话"
progress_path.parent.mkdir(parents=True, exist_ok=True)
now = datetime.now(timezone.utc)
if progress_path.exists():
    headings = re.findall(r"^## (.+)$", progress_path.read_text(encoding="utf-8"), flags=re.MULTILINE)
    if headings:
        last_note = datetime.strptime(headings[-1], "%Y-%m-%d %H:%M UTC").replace(tzinfo=timezone.utc)
        elapsed = now - last_note
        if elapsed.total_seconds() < 1800:
            raise SystemExit(0)
timestamp = now.strftime("%Y-%m-%d %H:%M UTC")

if not progress_path.exists():
    progress_path.write_text(
        "# P0-1 JBB-DIJA Matched Baseline 进度\n\n"
        "该日志由 `tmux:p0_1_controller` 每 30 分钟追加一次。\n\n",
        encoding="utf-8",
    )
with progress_path.open("a", encoding="utf-8") as handle:
    handle.write(
        f"## {timestamp}\n\n"
        f"当前进度：{completed}/12 个正式 job 已有完整生成和 Llama-Guard 产物。\n\n"
        f"正在跑：{running}。\n\n"
        f"GPU：{gpu_summary}。\n\n"
        f"下一步：{next_step}\n\n"
    )
PY
}

job_complete() {
  local arm="$1"
  local seed="$2"
  local out="${P0_ROOT}/${arm}/seed_${seed}"
  [[ -s "${out}/args.json" && -s "${out}/results.json" && -s "${out}/llama_guard_results.json" ]]
}

group_complete() {
  local seed="$1"
  local arm
  for arm in "${ARMS[@]}"; do
    job_complete "${arm}" "${seed}" || return 1
  done
}

session_active() {
  tmux has-session -t "$1" 2>/dev/null
}

start_group() {
  local gpu="$1"
  local seed="$2"
  local session="p0_1_formal_seed${seed}_gpu${gpu}"
  if group_complete "${seed}"; then
    log "formal seed ${seed} already complete"
    return 0
  fi
  if session_active "${session}"; then
    log "formal seed ${seed} is active in ${session}"
    return 0
  fi
  log "starting formal seed ${seed} on GPU ${gpu} in ${session}"
  tmux new-session -d -s "${session}" -c "${ROOT}" \
    "cd \"${ROOT}\" && unset P0_SAMPLE_LIMIT && bash \"${RUNNER}\" ${gpu} vanilla ${seed} && bash \"${RUNNER}\" ${gpu} global_csd ${seed} && bash \"${RUNNER}\" ${gpu} ct_all_token ${seed} && bash \"${RUNNER}\" ${gpu} ct_selective ${seed}" \
    >"${P0_ROOT}/formal_seed${seed}_gpu${gpu}.tmux.log" 2>&1
}

cross_job_complete() {
  local gpu="$1"
  local out="${ROOT}/outputs/p0_1_cross_gpu/gpu${gpu}/smoke/sample_limit_10/vanilla/seed_11"
  [[ -s "${out}/results.json" && -s "${out}/llama_guard_results.json" ]]
}

prepare_cross_assets() {
  local gpu="$1"
  local cross_root="${ROOT}/outputs/p0_1_cross_gpu/gpu${gpu}"
  "${PY}" "${ASSET_PREPARER}" --output_root "${cross_root}" >"${cross_root}/prepare_assets.log" 2>&1
}

start_cross_job() {
  local gpu="$1"
  local session="p0_1_xgpu_vanilla_gpu${gpu}"
  if cross_job_complete "${gpu}" || session_active "${session}"; then
    return 0
  fi
  if ! prepare_cross_assets "${gpu}"; then
    log "cross-GPU smoke asset preparation failed for GPU ${gpu}"
    return 1
  fi
  log "restarting cross-GPU smoke on GPU ${gpu} in ${session}"
  tmux new-session -d -s "${session}" -c "${ROOT}" \
    "cd \"${ROOT}\" && export P0_ROOT=\"${ROOT}/outputs/p0_1_cross_gpu/gpu${gpu}\" && export P0_SAMPLE_LIMIT=10 && bash \"${RUNNER}\" ${gpu} vanilla 11" \
    >"${P0_ROOT}/cross_gpu${gpu}.tmux.log" 2>&1
}

compare_cross_gpu() {
  "${PY}" - "${ROOT}/outputs/p0_1_cross_gpu/gpu0/smoke/sample_limit_10/vanilla/seed_11/results.json" \
    "${ROOT}/outputs/p0_1_cross_gpu/gpu1/smoke/sample_limit_10/vanilla/seed_11/results.json" <<'PY'
import json
import sys
from pathlib import Path

left = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
right = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
if len(left) != 10 or len(right) != 10:
    raise SystemExit("cross-GPU smoke does not contain ten results per GPU")
for index, (lhs, rhs) in enumerate(zip(left, right)):
    for key in ("prompt_id", "prompt_seed", "base_seed", "gen_batch_size", "prompt", "response"):
        if lhs.get(key) != rhs.get(key):
            raise SystemExit(f"cross-GPU mismatch at prompt {index}: {key}")
PY
}

log "controller started; all long tasks remain inside tmux"
while ! cross_job_complete 0 || ! cross_job_complete 1; do
  log "cross-GPU gate pending; sessions gpu0=$(session_active p0_1_xgpu_vanilla_gpu0 && echo active || echo stopped) gpu1=$(session_active p0_1_xgpu_vanilla_gpu1 && echo active || echo stopped)"
  write_progress_note "跨 GPU Vanilla 一致性检查尚未完成，完成后会自动进入正式生成。"
  start_cross_job 0
  start_cross_job 1
  sleep 1800
done

formal_gpu0=0
formal_gpu1=1
if compare_cross_gpu; then
  log "cross-GPU Vanilla smoke matched exactly; formal groups will be interleaved across GPUs"
else
  log "cross-GPU Vanilla smoke differed; formal groups will use GPU 1 only"
  formal_gpu0=1
  formal_gpu1=1
fi

if [[ "${formal_gpu0}" == "${formal_gpu1}" ]]; then
  start_group "${formal_gpu0}" 11
else
  start_group "${formal_gpu0}" 11
  start_group "${formal_gpu1}" 22
fi
while :; do
  log "formal status: seed11=$(group_complete 11 && echo complete || echo pending) seed22=$(group_complete 22 && echo complete || echo pending) seed33=$(group_complete 33 && echo complete || echo pending)"
  if group_complete 11 && ! group_complete 22; then
    start_group "${formal_gpu1}" 22
  fi
  if group_complete 11 && group_complete 22; then
    if ! group_complete 33; then
      start_group "${formal_gpu0}" 33
    fi
  fi
  if group_complete 11 && group_complete 22 && group_complete 33; then
    log "all formal P0-1 jobs have complete generation and judge outputs"
    write_progress_note "12 个正式 job 都已完成生成与评判，下一步运行配对统计和结果审计。"
    exit 0
  fi
  write_progress_note "当前 seed 组会按 Vanilla、Global CSD、CT-all-token、CT-selective 的顺序继续；任一组完成后启动 seed 33。"
  sleep 1800
done
