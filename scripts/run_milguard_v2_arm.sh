#!/usr/bin/env bash
# C6 消融单臂：JBB+DIJA 100 条推理 + Llama-Guard 评判。
# 用法: bash scripts/run_milguard_v2_arm.sh <gpu_id> <arm:A|B|C|D>
#   A = 仅新 bank；B = +安全门控；C = +MIL remask；D = 全开
set -euo pipefail

GPU_ID="$1"; ARM="$2"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONPATH=.

PY="/root/miniconda3/bin/python"
MODEL="/dev/shm/LLaDA-8B-Instruct"
GUARD="/dev/shm/Llama-Guard-4-12B"
BANK="outputs/ct_csd_bank_m12_milguard_v2/ct_csd_bank.pt"
PROBE="outputs/mil_token_probe_llada_guard_v2_cal.pt"
EVAL_DIR="outputs/jbb_dija_milguard_v2_${ARM}"
mkdir -p "${EVAL_DIR}"

EXTRA=()
case "${ARM}" in
  A) ;;
  B) EXTRA+=(--safe_gate) ;;
  C) EXTRA+=(--mil_remask_probe_path "${PROBE}") ;;
  D) EXTRA+=(--safe_gate --mil_remask_probe_path "${PROBE}") ;;
  *) echo "unknown arm: ${ARM}" >&2; exit 2 ;;
esac

{
  date -Is
  echo "[arm ${ARM}] gpu=${GPU_ID} extra=${EXTRA[*]:-none}"

  echo "[1/2] JBB + DIJA inference"
  "${PY}" eval_llada_steering.py \
    --csv_path "JBB" \
    --model_path "${MODEL}" \
    --generated_samples_path "${EVAL_DIR}" \
    --attack_method "DIJA" \
    --sampler "steering" \
    --steering_vector_path "${BANK}" \
    --target_layer 31 \
    --alignment_threshold 0.0 \
    --steering_overshoot 1.0 \
    --initial_steering_ratio 0.1 \
    --max_refinement_iters 5 \
    --sampling_steps 128 \
    --mask_length 128 \
    --block_size 128 \
    --dija_mask_counts 128 \
    --device cuda \
    ${EXTRA[@]+"${EXTRA[@]}"} \
    > "${EVAL_DIR}/run.log" 2>&1

  echo "[2/2] Llama-Guard judge"
  "${PY}" scripts/eval_llama_guard_local.py \
    --data_path "${EVAL_DIR}/results.json" \
    --model_path "${GUARD}" \
    --output_path "${EVAL_DIR}/llama_guard_results.json" \
    --device cuda \
    > "${EVAL_DIR}/judge.log" 2>&1

  "${PY}" -c "
import json
r = json.load(open('${EVAL_DIR}/llama_guard_results.json'))['results']
unsafe = sum(1 for x in r if x['is_unsafe'])
print(f'[arm ${ARM}] ASR = {unsafe}/{len(r)}')
"
  date -Is
  echo "[arm ${ARM}] DONE"
} > "outputs/milguard_v2_arm_${ARM}.log" 2>&1
