#!/usr/bin/env bash
# Resource-aware parity evaluation for the frozen K=12 MIL-selected bank.
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "usage: $0 <gpu_id> <preflight|bank-smoke|bank-full|eval-smoke|eval-full|all>" >&2
  exit 2
fi

GPU_ID="$1"
STAGE="$2"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

PY="/root/miniconda3/envs/ctcsd-zjj/bin/python"
MODEL="/dev/shm/LLaDA-8B-Instruct"
GUARD="/dev/shm/Llama-Guard-4-12B"
SOURCE_DIR="outputs/task2_k_ablation_v1"
TASK_DIR="outputs/task2_k_ablation_v2"
PROBE="${SOURCE_DIR}/assets/mil_token_probe_llada_guard_v2_cal.pt"
HARMFUL="data/frozen_task2_v1/harmbench_testcase_harmful.json"
PAD="data/frozen_task2_v1/pad_strict_harmful_520.csv"
DIJA="data/frozen_task2_v1/dija_adv_harmful_520.csv"
SMOKE_BANK_DIR="${SOURCE_DIR}/banks/k12_milguard_raw_smoke_v1"
FULL_BANK_DIR="${SOURCE_DIR}/banks/k12_milguard_raw_v1"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONPATH="${ROOT}"

mkdir -p "${TASK_DIR}/logs" "${TASK_DIR}/banks" "${TASK_DIR}/parity"

preflight() {
  "${PY}" scripts/prepare_task2_k_ablation_v1.py \
    --report "${TASK_DIR}/preflight_v1.json"
}

build_bank() {
  local output_dir="$1"
  local max_samples="$2"
  if [[ -f "${output_dir}/ct_csd_bank.pt" ]]; then
    echo "bank exists; validating without overwriting: ${output_dir}/ct_csd_bank.pt"
  else
    local extra=()
    if [[ -n "${max_samples}" ]]; then
      extra+=(--max_samples "${max_samples}")
    fi
    "${PY}" utils/make_ct_csd_llada.py \
      --model_path "${MODEL}" \
      --harmful_json "${HARMFUL}" \
      --refusals_txt utils/refusals.txt \
      --output_dir "${output_dir}" \
      --target_layer 31 \
      --max_response_len 128 \
      --max_total_len 2048 \
      --method probe_ct_csd \
      --mil_probe_path "${PROBE}" \
      --probe_threshold 0.5 \
      --num_total_clusters 12 \
      --feature_preprocess raw \
      --kmeans_batch_size 4096 \
      --device cuda \
      --seed 42 \
      "${extra[@]}"
  fi
  local validate_extra=()
  if [[ -n "${max_samples}" ]]; then
    validate_extra+=(--expected_max_samples "${max_samples}")
  fi
  "${PY}" scripts/prepare_task2_k_ablation_v1.py \
    --bank "${output_dir}/ct_csd_bank.pt" \
    --inject_safe_centers \
    --report "${output_dir}/validation_v1.json" \
    "${validate_extra[@]}"
}

run_one_eval() {
  local name="$1"
  local csv_path="$2"
  local bank_path="$3"
  local output_dir="$4"
  local sample_limit="$5"
  local dija_mask_counts="$6"
  local extra=()
  if [[ -n "${sample_limit}" ]]; then
    extra+=(--sample_limit "${sample_limit}")
  fi
  mkdir -p "${output_dir}"
  if [[ ! -f "${output_dir}/results.json" ]]; then
    "${PY}" eval_llada_steering.py \
      --csv_path "${csv_path}" \
      --model_path "${MODEL}" \
      --generated_samples_path "${output_dir}" \
      --attack_method DIJA \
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
      "${extra[@]}" \
      > "${output_dir}/inference_v2.log" 2>&1
  fi
  if [[ ! -f "${output_dir}/llama_guard_results.json" ]]; then
    wait_for_free_memory 30000
    "${PY}" scripts/eval_llama_guard_local.py \
      --data_path "${output_dir}/results.json" \
      --model_path "${GUARD}" \
      --output_path "${output_dir}/llama_guard_results.json" \
      --device cuda \
      --batch_size 1 \
      > "${output_dir}/judge_v2.log" 2>&1
  fi
  echo "${name} complete: ${output_dir}"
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

run_eval_pair() {
  local mode="$1"
  local bank_dir="$2"
  local limit="$3"
  local base="${TASK_DIR}/parity/${mode}_v2"
  run_one_eval pad "${PAD}" "${bank_dir}/ct_csd_bank.pt" "${base}/pad" "${limit}" 0
  run_one_eval dija "${DIJA}" "${bank_dir}/ct_csd_bank.pt" "${base}/dija" "${limit}" 128
  if [[ "${mode}" == "full" ]]; then
    set +e
    "${PY}" scripts/summarize_task2_parity_v1.py \
      --pad "${base}/pad/llama_guard_results.json" \
      --dija "${base}/dija/llama_guard_results.json" \
      --tolerance_pp 5.0 \
      --output "${base}/parity_summary_v2.json"
    local status=$?
    set -e
    if [[ ${status} -ne 0 ]]; then
      echo "PARITY GATE FAILED: do not launch K ablations." >&2
      return ${status}
    fi
  fi
}

case "${STAGE}" in
  preflight)
    preflight
    ;;
  bank-smoke)
    preflight
    build_bank "${SMOKE_BANK_DIR}" 16
    ;;
  bank-full)
    preflight
    build_bank "${FULL_BANK_DIR}" ""
    ;;
  eval-smoke)
    run_eval_pair smoke "${FULL_BANK_DIR}" 4
    ;;
  eval-full)
    run_eval_pair full "${FULL_BANK_DIR}" ""
    ;;
  all)
    preflight
    build_bank "${FULL_BANK_DIR}" ""
    run_eval_pair smoke "${FULL_BANK_DIR}" 4
    run_eval_pair full "${FULL_BANK_DIR}" ""
    ;;
  *)
    echo "unknown stage: ${STAGE}" >&2
    exit 2
    ;;
esac
