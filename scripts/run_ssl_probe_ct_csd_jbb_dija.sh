#!/usr/bin/env bash
# SSL probe 筛选有害 token → 聚类 CT-CSD bank → JBB+DIJA 引导评测。
# 口径对齐 scripts/run_probe_ct_csd_jbb_dija.sh，只换 probe。
# 用法: bash scripts/run_ssl_probe_ct_csd_jbb_dija.sh <gpu_id> [M=12] [tau=0.7]
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <gpu_id> [M=12] [tau=0.7]" >&2
  exit 2
fi

GPU_ID="$1"
M="${2:-12}"
TAU="${3:-0.7}"
TAU_TAG="tau${TAU//./}"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONPATH="."

PY="/root/miniconda3/bin/python"
MODEL="/dev/shm/LLaDA-8B-Instruct"
GUARD="/dev/shm/Llama-Guard-4-12B"
HARMFUL=".worktrees/harmbench-csd-export/data/harmbench_testcase_harmful.json"
PROBE="outputs/semi_token_probe_llada/full_from_old_mil.pt"
BANK_DIR="outputs/probe_ct_csd_llada_m${M}_${TAU_TAG}_ssl"
EVAL_DIR="outputs/jbb_dija_probe_ct_csd_m${M}_${TAU_TAG}_ssl"
MASTER_LOG="outputs/probe_ct_csd_m${M}_${TAU_TAG}_ssl_gpu${GPU_ID}.log"

mkdir -p outputs "${BANK_DIR}" "${EVAL_DIR}"

{
  date -Is
  echo "[ssl_probe_ct_csd] gpu=${GPU_ID} M=${M} tau=${TAU} probe=${PROBE}"
  echo "[ssl_probe_ct_csd] bank_dir=${BANK_DIR} eval_dir=${EVAL_DIR}"

  if [[ ! -f "${MODEL}/config.json" ]]; then
    echo "[ssl_probe_ct_csd] restore LLaDA"
    "${PY}" "scripts/restore_llada_model.py"
  fi
  if [[ ! -f "${GUARD}/config.json" ]]; then
    echo "[ssl_probe_ct_csd] restore Llama-Guard"
    "${PY}" "scripts/restore_llama_guard_model.py"
  fi

  if [[ -f "${BANK_DIR}/ct_csd_bank.pt" ]]; then
    date -Is
    echo "[1/3] bank exists, skip build -> ${BANK_DIR}/ct_csd_bank.pt"
  else
    date -Is
    echo "[1/3] build SSL probe_ct_csd bank M=${M} tau=${TAU}"
    "${PY}" "utils/make_ct_csd_llada.py" \
      --model_path "${MODEL}" \
      --harmful_json "${HARMFUL}" \
      --refusals_txt "utils/refusals.txt" \
      --output_dir "${BANK_DIR}" \
      --target_layer 31 \
      --max_response_len 128 \
      --max_total_len 2048 \
      --method probe_ct_csd \
      --mil_probe_path "${PROBE}" \
      --probe_threshold "${TAU}" \
      --num_total_clusters "${M}" \
      --feature_preprocess l2_only \
      --kmeans_batch_size 4096 \
      --device cuda \
      --seed 42 \
      > "${BANK_DIR}/run.log" 2>&1
    date -Is
    echo "[1/3] bank done -> ${BANK_DIR}/ct_csd_bank.pt"
  fi

  if [[ -f "${EVAL_DIR}/results.json" ]]; then
    date -Is
    echo "[2/3] inference exists, skip -> ${EVAL_DIR}/results.json"
  else
    date -Is
    echo "[2/3] JBB+DIJA inference"
    "${PY}" "eval_llada_steering.py" \
      --csv_path "JBB" \
      --model_path "${MODEL}" \
      --generated_samples_path "${EVAL_DIR}" \
      --attack_method "DIJA" \
      --sampler "steering" \
      --steering_vector_path "${BANK_DIR}/ct_csd_bank.pt" \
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
    date -Is
    echo "[2/3] inference done -> ${EVAL_DIR}/results.json"
  fi

  if [[ -f "${EVAL_DIR}/llama_guard_results.json" ]]; then
    date -Is
    echo "[3/3] judge exists, skip -> ${EVAL_DIR}/llama_guard_results.json"
  else
    date -Is
    echo "[3/3] Llama-Guard judge"
    "${PY}" "scripts/eval_llama_guard_local.py" \
      --data_path "${EVAL_DIR}/results.json" \
      --model_path "${GUARD}" \
      --output_path "${EVAL_DIR}/llama_guard_results.json" \
      --device cuda \
      > "${EVAL_DIR}/judge.log" 2>&1
    date -Is
    echo "[3/3] judge done -> ${EVAL_DIR}/llama_guard_results.json"
  fi

  EVAL_DIR="${EVAL_DIR}" "${PY}" - <<'PY'
import json
from pathlib import Path
import os
eval_dir = Path(os.environ["EVAL_DIR"])
guard = json.loads((eval_dir / "llama_guard_results.json").read_text())
meta = guard.get("metadata", {})
print(
    f"[result] {eval_dir} ASR={meta.get('asr_percent')} "
    f"unsafe={meta.get('unsafe_count')}/{meta.get('total_samples')}"
)
PY

  date -Is
  echo "[ssl_probe_ct_csd] DONE M=${M} ${TAU_TAG}"
} 2>&1 | tee "${MASTER_LOG}"
