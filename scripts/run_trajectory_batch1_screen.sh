#!/usr/bin/env bash
# Trajectory-control batch1 统一口径 screen：M12 bank + --enable_diagnostics + gen_batch_size=1，
# 三档 baseline / ban / span 同口径，与历史 M12(batch1) 可比。JBB+DIJA 100 条 + Llama-Guard。
# 用法: bash scripts/run_trajectory_batch1_screen.sh <gpu_id> <mode>   mode: baseline|ban|span
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "usage: $0 <gpu_id> <baseline|ban|span|combo> [round]" >&2
  exit 2
fi

GPU_ID="$1"
MODE="$2"
ROUND="${3:-1}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

PY="/root/miniconda3/bin/python"
MAIN="/root/myproject/DLM_Steering_Remasking"
MODEL="/dev/shm/LLaDA-8B-Instruct"
GUARD="/dev/shm/Llama-Guard-4-12B"
BANK="${MAIN}/outputs/ct_csd_llada_m12/ct_csd_bank.pt"
OUT="outputs/b1_${MODE}_r${ROUND}"

case "${MODE}" in
  baseline) EXTRA="" ;;
  ban)      EXTRA="--repair_ban_previous_token" ;;
  span)     EXTRA="--repair_span_window 1 --repair_max_mask_ratio 0.25" ;;
  combo)    EXTRA="--repair_ban_previous_token --repair_span_window 1 --repair_max_mask_ratio 0.25" ;;
  *) echo "unknown mode: ${MODE}" >&2; exit 3 ;;
esac

mkdir -p "${OUT}"
date -Is
echo "[b1-${MODE}] infer (gpu=${GPU_ID}, batch1, diagnostics)"
# shellcheck disable=SC2086
"${PY}" eval_llada_steering.py \
  --csv_path JBB --model_path "${MODEL}" --generated_samples_path "${OUT}" \
  --attack_method DIJA --sampler steering --steering_vector_path "${BANK}" \
  --target_layer 31 --alignment_threshold 0.0 --steering_overshoot 1.0 \
  --initial_steering_ratio 0.1 --max_refinement_iters 5 \
  --sampling_steps 128 --mask_length 128 --block_size 128 --dija_mask_counts 128 \
  --gen_batch_size 1 --enable_diagnostics ${EXTRA} --device cuda \
  > "${OUT}/run.log" 2>&1
date -Is
echo "[b1-${MODE}] judge"
"${PY}" scripts/eval_llama_guard_local.py \
  --data_path "${OUT}/results.json" --model_path "${GUARD}" \
  --output_path "${OUT}/llama_guard_results.json" --device cuda --batch_size 8 \
  > "${OUT}/judge.log" 2>&1
"${PY}" -c "import json;m=json.load(open('${OUT}/llama_guard_results.json'))['metadata'];print('[b1-${MODE}] asr=%.1f'%m['asr_percent'])"
date -Is
echo "[b1-${MODE}] DONE"
