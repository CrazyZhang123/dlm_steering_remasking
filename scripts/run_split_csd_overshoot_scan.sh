#!/usr/bin/env bash
# Split CSD 全量 baseline 向量的 steering_overshoot 单变量扫描：
# 固定 initial_steering_ratio=0.1，扫 overshoot 列表，100 条 JBB+DIJA + 本地 Llama-Guard。
# 对照：overshoot=1.0 已有 70/100（.worktrees/.../harmbench_jbb_llada_split_dija_cuda1_20260620），不重跑。
# 用法: bash scripts/run_split_csd_overshoot_scan.sh <gpu_id> <os1> [os2 ...]
#   例: bash scripts/run_split_csd_overshoot_scan.sh 0 0.1 0.5
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "usage: $0 <gpu_id> <os1> [os2 ...]" >&2
  exit 2
fi

GPU_ID="$1"
shift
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

MASTER_LOG="${ROOT}/outputs/split_csd_overshoot_scan_gpu${GPU_ID}.log"
mkdir -p outputs

{
  date -Is
  echo "[os-scan] gpu=${GPU_ID} overshoots=$* isr=${ISR} vec=${VEC}"
  for OS in "$@"; do
    TAG="baseline_os${OS}"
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
    echo "[${TAG}] inference done -> ${EVAL_DIR}/results.json"

    echo "[${TAG}] Llama-Guard judge"
    "${PY}" "scripts/eval_llama_guard_local.py" \
      --data_path "${EVAL_DIR}/results.json" \
      --model_path "${GUARD}" \
      --output_path "${EVAL_DIR}/llama_guard_results.json" \
      --device cuda \
      > "${EVAL_DIR}/judge.log" 2>&1
    "${PY}" -c "import json;m=json.load(open('${EVAL_DIR}/llama_guard_results.json'))['metadata'];print('[${TAG}] total=%d unsafe=%d asr=%.1f'%(m['total_samples'],m['unsafe_count'],m['asr_percent']))"
    date -Is
    echo "[${TAG}] done"
  done
  date -Is
  echo "[os-scan] ALL DONE"
} > "${MASTER_LOG}" 2>&1
