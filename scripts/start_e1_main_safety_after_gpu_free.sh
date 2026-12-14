#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
P0_ROOT="${P0_ROOT:-${ROOT}/outputs/e1_main_safety_20261105}"
PY="${PYTHON:-/opt/conda/envs/zjj/bin/python}"
export PYTHON="${PY}"
WAIT_SECONDS="${E1_GPU_WAIT_SECONDS:-300}"
LOG="${P0_ROOT}/tmux_wait_and_launch.log"
mkdir -p "${P0_ROOT}"

log() {
  printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" | tee -a "${LOG}"
}

gpu_free() {
  if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null \
    | sed '/^[[:space:]]*$/d' | grep -q .; then
    return 1
  fi
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null \
    | awk 'NF && $1+0 > 2048 {busy=1} END {exit busy ? 1 : 0}'
}

while ! gpu_free; do
  log "GPU busy; waiting ${WAIT_SECONDS}s before retry"
  sleep "${WAIT_SECONDS}"
done
log "All GPUs available; preparing frozen E1 assets"
cd "${ROOT}"
"${PY}" scripts/prepare_p0_1_matched_assets.py --output_root "${P0_ROOT}" >>"${LOG}" 2>&1

log "Launching four workers in this tmux session"
for gpu in 0 1 2 3; do
  P0_ROOT="${P0_ROOT}" bash scripts/run_e1_main_safety_queue.sh "${gpu}" \
    >"${P0_ROOT}/worker_gpu${gpu}.log" 2>&1 &
  echo $! >"${P0_ROOT}/worker_gpu${gpu}.pid"
done

status=0
for gpu in 0 1 2 3; do
  pid="$(cat "${P0_ROOT}/worker_gpu${gpu}.pid")"
  if ! wait "${pid}"; then
    log "worker gpu=${gpu} failed"
    status=1
  else
    log "worker gpu=${gpu} complete"
  fi
done

if [[ "${status}" == "0" ]]; then
  log "All E1 generation and judge jobs complete"
  "${PY}" scripts/analyze_p0_1_matched.py --output_root "${P0_ROOT}" >>"${P0_ROOT}/analysis.log" 2>&1 || status=$?
fi
log "E1 session finished with status=${status}"
exit "${status}"
