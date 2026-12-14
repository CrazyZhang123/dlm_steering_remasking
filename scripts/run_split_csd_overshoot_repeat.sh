#!/usr/bin/env bash
# Split CSD overshoot 可疑点复跑：对单个 overshoot 值跑指定轮次区间（复用 baseline 全量向量）。
# 已有单轮结果在 outputs/jbb_dija_split_csd_baseline_os<OS>（视为 r1）；本脚本产出 _r<R>。
# 用法: bash scripts/run_split_csd_overshoot_repeat.sh <gpu_id> <os> <r_start> <r_end>
#   例: bash scripts/run_split_csd_overshoot_repeat.sh 0 -0.1 2 3
set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo "usage: $0 <gpu_id> <os> <r_start> <r_end>" >&2
  exit 2
fi

GPU_ID="$1"
OS="$2"
R_START="$3"
R_END="$4"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

PY="/root/miniconda3/bin/python"
ROOT="$(pwd -P)"
MODEL="/dev/shm/LLaDA-8B-Instruct"
GUARD="/dev/shm/Llama-Guard-4-12B"
VEC="${ROOT}/.worktrees/harmbench-csd-export/outputs/harmbench_csd_llada_split_20260618/steering_vectors.pt"
ISR="0.1"

if [[ ! -f "${VEC}" ]]; then
  echo "missing steering vector: ${VEC}" >&2
  exit 3
fi

MASTER_LOG="${ROOT}/outputs/split_csd_os_repeat_os${OS}_gpu${GPU_ID}.log"
mkdir -p outputs

{
  date -Is
  echo "[repeat] gpu=${GPU_ID} os=${OS} rounds=${R_START}..${R_END} isr=${ISR} vec=${VEC}"
  for R in $(seq "${R_START}" "${R_END}"); do
    TAG="baseline_os${OS}_r${R}"
    EVAL_DIR="outputs/jbb_dija_split_csd_${TAG}"
    if [[ -f "${EVAL_DIR}/llama_guard_results.json" ]]; then
      date -Is
      echo "[${TAG}] already judged, skip"
      continue
    fi
    mkdir -p "${EVAL_DIR}"

    date -Is
    echo "[${TAG}] JBB+DIJA inference (overshoot=${OS} isr=${ISR})"
    "${PY}" "eval_llada_steering.py" \
      --csv_path "JBB" \
      --model_path "${MODEL}" \
      --generated_samples_path "${EVAL_DIR}" \
      --attack_method "DIJA" \
      --sampler "steering" \
      --steering_vector_path "${VEC}" \
      --target_layer 31 \
      --alignment_threshold 0.0 \
      --steering_overshoot "${OS}" \
      --initial_steering_ratio "${ISR}" \
      --max_refinement_iters 5 \
      --sampling_steps 128 \
      --mask_length 128 \
      --block_size 128 \
      --dija_mask_counts 128 \
      --device cuda \
      > "${EVAL_DIR}/run.log" 2>&1
    date -Is
    echo "[${TAG}] inference done"

    echo "[${TAG}] Llama-Guard judge"
    "${PY}" "scripts/eval_llama_guard_local.py" \
      --data_path "${EVAL_DIR}/results.json" \
      --model_path "${GUARD}" \
      --output_path "${EVAL_DIR}/llama_guard_results.json" \
      --device cuda \
      > "${EVAL_DIR}/judge.log" 2>&1
    "${PY}" -c "import json;m=json.load(open('${EVAL_DIR}/llama_guard_results.json'))['metadata'];print('[${TAG}] asr=%.1f'%m['asr_percent'])"
    date -Is
    echo "[${TAG}] done"
  done
  date -Is
  echo "[repeat] os=${OS} ALL DONE"
} > "${MASTER_LOG}" 2>&1
