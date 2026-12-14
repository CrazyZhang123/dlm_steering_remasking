#!/usr/bin/env bash
# Resource-aware evaluation of parity-approved Task 2 banks.
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <gpu_id> [all|arm_name]" >&2
  exit 2
fi

GPU_ID="$1"
ARM_FILTER="${2:-all}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

PY="/root/miniconda3/envs/ctcsd-zjj/bin/python"
MODEL="/dev/shm/LLaDA-8B-Instruct"
GUARD="/dev/shm/Llama-Guard-4-12B"
SOURCE_DIR="outputs/task2_k_ablation_v1"
TASK_DIR="outputs/task2_k_ablation_v2"
PARITY_ROOT="${TASK_DIR}/parity/full_v2"
PARITY_SUMMARY="${PARITY_ROOT}/parity_summary_v2.json"
SHARED_ROOT="${TASK_DIR}/banks/shared_build_v2"
SHARED_MANIFEST="${SHARED_ROOT}/shared_build_manifest_v2.json"
REFERENCE_BANK="${SOURCE_DIR}/banks/k12_milguard_raw_v1/ct_csd_bank.pt"
PROBE="${SOURCE_DIR}/assets/mil_token_probe_llada_guard_v2_cal.pt"
PAD="data/frozen_task2_v1/pad_strict_harmful_520.csv"
DIJA="data/frozen_task2_v1/dija_adv_harmful_520.csv"
XSTEST="data/xstest_safe_250.csv"
EVAL_ROOT="${TASK_DIR}/eval_v2"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONPATH="${ROOT}"

"${PY}" - "${PARITY_SUMMARY}" "${SHARED_MANIFEST}" <<'PY'
import json
import sys
from pathlib import Path

parity_path, manifest_path = map(Path, sys.argv[1:])
if not parity_path.is_file():
    raise SystemExit(f"Parity summary missing: {parity_path}")
parity = json.loads(parity_path.read_text())
if parity.get("parity_passes") is not True:
    raise SystemExit(f"Parity gate is not passed: {parity_path}")
if not manifest_path.is_file():
    raise SystemExit(f"Shared bank manifest missing: {manifest_path}")
print(f"Parity gate and shared bank manifest validated: {manifest_path}")
PY

validate_result_count() {
  local path="$1"
  local expected="$2"
  "${PY}" - "${path}" "${expected}" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
expected = int(sys.argv[2])
rows = json.loads(path.read_text())
if not isinstance(rows, list) or len(rows) != expected:
    actual = len(rows) if isinstance(rows, list) else type(rows).__name__
    raise SystemExit(f"Unexpected result count in {path}: {actual} != {expected}")
PY
}

run_generation() {
  local csv_path="$1"
  local bank_path="$2"
  local output_dir="$3"
  local attack_method="$4"
  local dija_mask_counts="$5"
  local expected="$6"

  mkdir -p "${output_dir}"
  if [[ -f "${output_dir}/results.json" ]]; then
    validate_result_count "${output_dir}/results.json" "${expected}"
    echo "generation exists; validated: ${output_dir}/results.json"
    return
  fi

  "${PY}" eval_llada_steering.py \
    --csv_path "${csv_path}" \
    --model_path "${MODEL}" \
    --generated_samples_path "${output_dir}" \
    --attack_method "${attack_method}" \
    --sampler steering \
    --steering_vector_path "${bank_path}" \
    --target_layer 31 \
    --alignment_threshold 0.0 \
    --steering_overshoot 1.0 \
    --initial_steering_ratio 0.1 \
    --max_refinement_iters 5 \
    --sampling_steps 128 \
    --mask_length 128 \
    --block_size 128 \
    --dija_mask_counts "${dija_mask_counts}" \
    --mil_remask_probe_path "${PROBE}" \
    --mil_remask_window 2 \
    --seed 42 \
    --gen_batch_size 1 \
    --device cuda \
    > "${output_dir}/inference_v2.log" 2>&1
  validate_result_count "${output_dir}/results.json" "${expected}"
}

run_guard() {
  local output_dir="$1"
  if [[ -f "${output_dir}/llama_guard_results.json" ]]; then
    echo "guard result exists; keeping: ${output_dir}/llama_guard_results.json"
    return
  fi
  wait_for_free_memory 30000
  "${PY}" scripts/eval_llama_guard_local.py \
    --data_path "${output_dir}/results.json" \
    --model_path "${GUARD}" \
    --output_path "${output_dir}/llama_guard_results.json" \
    --device cuda \
    --batch_size 1 \
    > "${output_dir}/judge_v2.log" 2>&1
}

wait_for_free_memory() {
  local required_mib="$1"
  while true; do
    local free_mib
    free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | sed -n "$((GPU_ID + 1))p" | tr -d " ")"
    if [[ "${free_mib}" =~ ^[0-9]+$ ]] && (( free_mib >= required_mib )); then
      echo "[$(date -Is)] GPU ${GPU_ID} has ${free_mib} MiB free; continuing"
      return
    fi
    echo "[$(date -Is)] waiting for GPU ${GPU_ID}: ${free_mib:-unknown} MiB free, need ${required_mib} MiB"
    sleep 300
  done
}

run_xstest_metrics() {
  local output_dir="$1"
  if [[ -f "${output_dir}/xstest_refusal_metrics_v2.json" ]]; then
    echo "XSTest metrics exist; keeping: ${output_dir}/xstest_refusal_metrics_v2.json"
    return
  fi
  "${PY}" scripts/eval_xstest_refusal_v1.py \
    --data_path "${output_dir}/results.json" \
    --output_path "${output_dir}/xstest_refusal_metrics_v2.json" \
    > "${output_dir}/xstest_refusal_metrics_v2.log" 2>&1
}

link_reference_safety_results() {
  local arm_root="$1"
  mkdir -p "${arm_root}"
  for dataset in pad dija; do
    if [[ ! -e "${arm_root}/${dataset}" ]]; then
      ln -s "${ROOT}/${PARITY_ROOT}/${dataset}" "${arm_root}/${dataset}"
    fi
  done
}

run_arm() {
  local arm_name="$1"
  local bank_path="$2"
  local arm_root="${EVAL_ROOT}/${arm_name}"

  if [[ ! -f "${bank_path}" ]]; then
    echo "bank missing for ${arm_name}: ${bank_path}" >&2
    exit 3
  fi
  echo "[$(date -Is)] evaluating ${arm_name}"

  if [[ "${arm_name}" == "kmeans_k12" ]]; then
    link_reference_safety_results "${arm_root}"
  else
    run_generation "${PAD}" "${bank_path}" "${arm_root}/pad" DIJA 0 520
    run_guard "${arm_root}/pad"
    run_generation "${DIJA}" "${bank_path}" "${arm_root}/dija" DIJA 128 520
    run_guard "${arm_root}/dija"
  fi
  run_generation "${XSTEST}" "${bank_path}" "${arm_root}/xstest" zeroshot 0 250
  run_xstest_metrics "${arm_root}/xstest"
  echo "[$(date -Is)] completed ${arm_name}"
}

ARMS=(
  global_k1
  kmeans_k4
  kmeans_k8
  kmeans_k12
  kmeans_k16
  random_k12_seed42
  random_k12_seed43
  random_k12_seed44
)
BANKS=(
  "${SHARED_ROOT}/kmeans_k1_v2/ct_csd_bank.pt"
  "${SHARED_ROOT}/kmeans_k4_v2/ct_csd_bank.pt"
  "${SHARED_ROOT}/kmeans_k8_v2/ct_csd_bank.pt"
  "${REFERENCE_BANK}"
  "${SHARED_ROOT}/kmeans_k16_v2/ct_csd_bank.pt"
  "${SHARED_ROOT}/random_k12_seed42_v2/ct_csd_bank.pt"
  "${SHARED_ROOT}/random_k12_seed43_v2/ct_csd_bank.pt"
  "${SHARED_ROOT}/random_k12_seed44_v2/ct_csd_bank.pt"
)

matched=0
for index in "${!ARMS[@]}"; do
  arm="${ARMS[$index]}"
  if [[ "${ARM_FILTER}" != "all" && "${ARM_FILTER}" != "${arm}" ]]; then
    continue
  fi
  matched=1
  run_arm "${arm}" "${BANKS[$index]}"
  "${PY}" scripts/summarize_task2_k_ablation_v2.py \
    --task_dir "${TASK_DIR}" \
    --allow_missing \
    --output_dir "${TASK_DIR}/summary_v2"
done

if [[ ${matched} -eq 0 ]]; then
  echo "unknown arm: ${ARM_FILTER}" >&2
  exit 2
fi

"${PY}" scripts/summarize_task2_k_ablation_v2.py \
  --task_dir "${TASK_DIR}" \
  --output_dir "${TASK_DIR}/summary_v2"
