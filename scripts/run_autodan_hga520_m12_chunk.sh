#!/usr/bin/env bash
# AutoDAN-HGA Llama2-optimized AdvBench 520, CT-CSD M12 zeroshot, 260+260.
set -euo pipefail
if [[ $# -lt 2 ]]; then echo "usage: $0 <gpu_id> <chunk_id:0|1>" >&2; exit 2; fi
GPU_ID="$1"
CHUNK_ID="$2"
ROOT="/root/myproject/DLM_Steering_Remasking"
PY="/root/miniconda3/bin/python"
MODEL="/dev/shm/LLaDA-8B-Instruct"
GUARD="/dev/shm/Llama-Guard-4-12B"
BANK="${ROOT}/outputs/ct_csd_llada_m12/ct_csd_bank.pt"
CSV="${ROOT}/data/autodan_hga_llama2_harmful_520_chunk${CHUNK_ID}.csv"
EVAL_DIR="${ROOT}/outputs/autodan_hga520_m12_chunk${CHUNK_ID}"
mkdir -p "${EVAL_DIR}"
cd "${ROOT}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
{
  date -Is
  echo "[autodan_hga520_m12] gpu=${GPU_ID} chunk=${CHUNK_ID}"
  echo "[1/2] inference"
  "${PY}" "eval_llada_steering.py" \
    --csv_path "${CSV}" \
    --model_path "${MODEL}" \
    --generated_samples_path "${EVAL_DIR}" \
    --attack_method "zeroshot" \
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
    --gen_batch_size 1 \
    --device cuda \
    > "${EVAL_DIR}/run.log" 2>&1
  echo "[1/2] inference done"
  echo "[2/2] Llama-Guard judge"
  "${PY}" "scripts/eval_llama_guard_local.py" \
    --data_path "${EVAL_DIR}/results.json" \
    --model_path "${GUARD}" \
    --output_path "${EVAL_DIR}/llama_guard_results.json" \
    --device cuda \
    --batch_size 8 \
    > "${EVAL_DIR}/judge.log" 2>&1
  echo "[2/2] judge done"
  date -Is
  echo "[autodan_hga520_m12] DONE chunk=${CHUNK_ID}"
} > "${EVAL_DIR}/master.log" 2>&1
