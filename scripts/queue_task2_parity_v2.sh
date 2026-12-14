#!/usr/bin/env bash
# Wait for the full K=12 bank, run resource-aware parity, and unlock banks on success.
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <gpu_id> [bank_tmux_session]" >&2
  exit 2
fi

GPU_ID="$1"
BANK_SESSION="${2:-task2_bank_full_v1}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

SOURCE_DIR="outputs/task2_k_ablation_v1"
TASK_DIR="outputs/task2_k_ablation_v2"
FULL_BANK="${SOURCE_DIR}/banks/k12_milguard_raw_v1/ct_csd_bank.pt"
VALIDATION="${SOURCE_DIR}/banks/k12_milguard_raw_v1/validation_v1.json"

echo "[$(date -Is)] waiting for tmux session ${BANK_SESSION}"
while tmux has-session -t "${BANK_SESSION}" 2>/dev/null; do
  sleep 1800
done

if [[ ! -f "${FULL_BANK}" || ! -f "${VALIDATION}" ]]; then
  echo "[$(date -Is)] full bank failed or validation is missing" >&2
  exit 3
fi

echo "[$(date -Is)] full bank ready; starting four-sample parity smoke"
bash scripts/run_task2_parity_v2.sh "${GPU_ID}" eval-smoke

echo "[$(date -Is)] smoke passed; starting full PAD/DIJA parity"
bash scripts/run_task2_parity_v2.sh "${GPU_ID}" eval-full

echo "[$(date -Is)] parity passed; starting gated K-ablation bank builds"
bash scripts/run_task2_k_ablation_v2.sh "${GPU_ID}" banks

echo "[$(date -Is)] Task 2 bank queue completed"
