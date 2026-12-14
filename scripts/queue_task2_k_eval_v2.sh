#!/usr/bin/env bash
# Wait for the parity/shared-bank queue, then run all Task 2 evaluations.
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <gpu_id> [upstream_tmux_session]" >&2
  exit 2
fi

GPU_ID="$1"
UPSTREAM_SESSION="${2:-task2_parity_queue_v2}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

echo "[$(date -Is)] waiting for tmux session ${UPSTREAM_SESSION}"
while tmux has-session -t "${UPSTREAM_SESSION}" 2>/dev/null; do
  sleep 300
done

echo "[$(date -Is)] upstream queue ended; validating gate and starting evaluations"
bash scripts/run_task2_k_eval_v2.sh "${GPU_ID}" all
echo "[$(date -Is)] Task 2 K-ablation evaluations completed"
