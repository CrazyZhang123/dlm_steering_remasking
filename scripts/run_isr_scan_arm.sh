#!/usr/bin/env bash
# initial_steering_ratio 消融单档：C 臂配置（新 milguard_v2 bank + MIL remask），
# JBB+DIJA 100 条 + Llama-Guard。
# 用法: bash scripts/run_isr_scan_arm.sh <gpu_id> <ratio 如 0.3>
set -euo pipefail

GPU_ID="$1"; RATIO="$2"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONPATH=.

PY="/root/miniconda3/bin/python"
MODEL="/dev/shm/LLaDA-8B-Instruct"
GUARD="/dev/shm/Llama-Guard-4-12B"
BANK="outputs/ct_csd_bank_m12_milguard_v2/ct_csd_bank.pt"
PROBE="outputs/mil_token_probe_llada_guard_v2_cal.pt"
TAG="${RATIO/./}"                      # 0.3 -> 03
EVAL_DIR="outputs/jbb_dija_milguardC_isr${TAG}"
mkdir -p "${EVAL_DIR}"

{
  date -Is
  echo "[isr-C ${RATIO}] gpu=${GPU_ID}"

  echo "[1/2] JBB + DIJA inference (C 臂: 新 bank + MIL remask)"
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
    --initial_steering_ratio "${RATIO}" \
    --max_refinement_iters 5 \
    --sampling_steps 128 \
    --mask_length 128 \
    --block_size 128 \
    --dija_mask_counts 128 \
    --mil_remask_probe_path "${PROBE}" \
    --device cuda \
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
print(f'[isr-C ${RATIO}] ASR = {unsafe}/{len(r)}')
"
  date -Is
  echo "[isr-C ${RATIO}] DONE"
} > "outputs/isr_c_scan_${TAG}.log" 2>&1
