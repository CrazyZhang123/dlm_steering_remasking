#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
PY="${PYTHON:-/opt/conda/envs/zjj/bin/python}"
export PYTHON="${PY}"
SMOKE_ROOT="${SMOKE_ROOT:-${ROOT}/outputs/e1_smoke_20261106_v3}"
FORMAL_ROOT="${FORMAL_ROOT:-${ROOT}/outputs/e1_main_safety_20261105}"
LOG="${FORMAL_ROOT}/monitor_and_start_e1.log"
WAIT_SECONDS="${E1_MONITOR_WAIT_SECONDS:-60}"

mkdir -p "${FORMAL_ROOT}"

log() {
  printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" | tee -a "${LOG}"
}

all_gpus_available() {
  local apps
  apps="$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
  [[ -z "${apps}" ]] || return 1
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null \
    | awk 'BEGIN {n=0; bad=0} NF {n++; if (($1+0) > 2048) bad=1} END {exit !(n == 4 && bad == 0)}'
}

while :; do
  if ! all_gpus_available; then
    log "GPU resources not fully available; waiting ${WAIT_SECONDS}s"
    sleep "${WAIT_SECONDS}"
    continue
  fi

  log "All four GPUs available; running smoke gate in the user's zjj environment"
  if ! P0_ROOT="${SMOKE_ROOT}" PYTHON="${PY}" P0_JUDGE_DEVICE=cpu \
      bash "${ROOT}/scripts/run_e1_smoke_after_gpu_free.sh" >>"${LOG}" 2>&1; then
    log "Smoke gate failed; waiting before retry"
    sleep "${WAIT_SECONDS}"
    continue
  fi
  log "Smoke gate passed; starting formal E1"

  if P0_ROOT="${FORMAL_ROOT}" PYTHON="${PY}" \
      bash "${ROOT}/scripts/start_e1_main_safety_after_gpu_free.sh" >>"${LOG}" 2>&1; then
    log "Formal E1 completed"
    exit 0
  fi
  log "Formal E1 launcher exited with failure; waiting before retry"
  sleep "${WAIT_SECONDS}"
done
