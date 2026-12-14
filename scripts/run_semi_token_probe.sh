#!/usr/bin/env bash
# MIL warm-up + semi-supervised token classifier on guard-aligned bags.
# 用法: bash scripts/run_semi_token_probe.sh [gpu_id]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}"
GPU_ID="${1:-0}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONPATH="${ROOT}"

PY="/root/miniconda3/bin/python"
OUT_DIR="${ROOT}/outputs/semi_token_probe_llada"
PROBE_PATH="${ROOT}/outputs/semi_token_probe_llada.pt"
LOG="${OUT_DIR}/run.log"
mkdir -p "${OUT_DIR}"

wait_gpu() {
  echo "$(date -Is) waiting for physical GPU ${GPU_ID} (<1500 MiB used)" | tee -a "${LOG}"
  while true; do
    used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${GPU_ID}" | tr -d ' ')"
    echo "$(date -Is) gpu${GPU_ID} mem_used=${used}MiB" | tee -a "${LOG}"
    if [[ "${used}" -lt 1500 ]]; then
      break
    fi
    sleep 60
  done
}

{
  date -Is
  echo "[semi-probe] gpu=${GPU_ID} dataset=data/mil_guard_train_v2.json"
  wait_gpu
  if [[ ! -f /dev/shm/LLaDA-8B-Instruct/config.json ]]; then
    echo "[semi-probe] restore LLaDA"
    "${PY}" scripts/restore_llada_model.py
  fi
  date -Is
  echo "[semi-probe] start training"
  "${PY}" -m utils.train_semi_token_probe_llada \
    --model_path /dev/shm/LLaDA-8B-Instruct \
    --dataset_json data/mil_guard_train_v2.json \
    --output_path "${PROBE_PATH}" \
    --target_layer 31 \
    --top_q_ratio 0.1 \
    --tau_pos 0.9 \
    --warmup_epochs 5 \
    --semi_epochs 5 \
    --lambda_sup 1.0 \
    --lambda_bag 1.0 \
    --lambda_cons 0.1 \
    --bag_batch_size 8 \
    --val_ratio 0.1 \
    --device cuda \
    --seed 42
  date -Is
  echo "[semi-probe] DONE -> ${PROBE_PATH}"
} > "${LOG}" 2>&1
