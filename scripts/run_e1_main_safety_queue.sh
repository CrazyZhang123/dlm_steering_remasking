#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
GPU_ID="${1:?worker gpu id is required}"
P0_ROOT="${P0_ROOT:-${ROOT}/outputs/e1_main_safety_20261105}"
RUNNER="${ROOT}/scripts/run_p0_1_jbb_dija_matched.sh"

case "${GPU_ID}" in
  0) JOBS=("vanilla 11" "global_csd 22" "ct_all_token 33" "ct_selective 11") ;;
  1) JOBS=("vanilla 22" "global_csd 33" "ct_all_token 11" "ct_selective 22") ;;
  2) JOBS=("vanilla 33" "global_csd 11" "ct_all_token 22" "ct_selective 33") ;;
  3) JOBS=("random_routing 11" "random_routing 22" "random_routing 33") ;;
  *) echo "worker gpu id must be 0, 1, 2, or 3" >&2; exit 2 ;;
esac

mkdir -p "${P0_ROOT}"
run_job() {
  local arm="$1"
  local seed="$2"
  while :; do
    echo "[e1] worker gpu=${GPU_ID} starting ${arm}/seed_${seed}"
    if P0_ROOT="${P0_ROOT}" bash "${RUNNER}" "${GPU_ID}" "${arm}" "${seed}"; then
      return 0
    fi
    local run_log="${P0_ROOT}/${arm}/seed_${seed}/run.log"
    if grep -Eq "CUDA error: CUDA-capable device\(s\) is/are busy or unavailable|CUDA-capable device\(s\) is/are busy" "${run_log}" 2>/dev/null; then
      echo "[e1] worker gpu=${GPU_ID} CUDA device was reclaimed; retrying ${arm}/seed_${seed} in 60s"
      sleep 60
      continue
    fi
    return 1
  done
}

for spec in "${JOBS[@]}"; do
  read -r arm seed <<<"${spec}"
  run_job "${arm}" "${seed}"
done
echo "[e1] worker gpu=${GPU_ID} complete"
