#!/usr/bin/env bash
# Build versioned Task 2 banks only after the v2 K=12 parity gate passes.
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <gpu_id> [banks|eval]" >&2
  exit 2
fi

GPU_ID="$1"
STAGE="${2:-banks}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

PY="/root/miniconda3/envs/ctcsd-zjj/bin/python"
SOURCE_DIR="outputs/task2_k_ablation_v1"
TASK_DIR="outputs/task2_k_ablation_v2"
PARITY_SUMMARY="${TASK_DIR}/parity/full_v2/parity_summary_v2.json"
MODEL="/dev/shm/LLaDA-8B-Instruct"
PROBE="${SOURCE_DIR}/assets/mil_token_probe_llada_guard_v2_cal.pt"
HARMFUL="data/frozen_task2_v1/harmbench_testcase_harmful.json"
REFERENCE_BANK="${SOURCE_DIR}/banks/k12_milguard_raw_v1/ct_csd_bank.pt"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONPATH="${ROOT}"

"${PY}" - "${PARITY_SUMMARY}" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.is_file():
    raise SystemExit(f"Parity summary missing: {path}")
summary = json.loads(path.read_text())
if summary.get("parity_passes") is not True:
    raise SystemExit(f"Parity gate is not passed: {path}")
print(f"Parity gate passed: {path}")
PY

case "${STAGE}" in
  banks)
    SHARED_ROOT="${TASK_DIR}/banks/shared_build_v2"
    if [[ -e "${SHARED_ROOT}" ]]; then
      echo "Shared ablation output already exists; refusing to overwrite: ${SHARED_ROOT}" >&2
      exit 5
    fi
    "${PY}" scripts/make_task2_ablation_banks_v2.py \
      --model_path "${MODEL}" \
      --harmful_json "${HARMFUL}" \
      --refusals_txt utils/refusals.txt \
      --mil_probe_path "${PROBE}" \
      --reference_bank "${REFERENCE_BANK}" \
      --output_root "${SHARED_ROOT}" \
      --k_values 1,4,8,16 \
      --random_seeds 42,43,44 \
      --probe_threshold 0.5 \
      --target_layer 31 \
      --device cuda \
      --seed 42
    ;;
  eval)
    echo "Evaluation stage intentionally locked until bank generation and parity review are complete." >&2
    exit 4
    ;;
  *)
    echo "unknown stage: ${STAGE}" >&2
    exit 2
    ;;
esac
