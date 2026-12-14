#!/usr/bin/env bash
# Span window 消融：单变量地扫 --repair_span_window，其余与 trajectory batch1 四臂表同口径
# （M12 bank + --enable_diagnostics + gen_batch_size=1 + max_mask_ratio=0.25 固定）。
# 与已有 span(w=1)=71.0 直接可比。串行跑传入的多个 window 值。
# 用法: bash scripts/run_span_window_scan.sh <gpu_id> <round> <w1> [w2 ...]
#   例: bash scripts/run_span_window_scan.sh 1 1 2 3 4 5 6
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "usage: $0 <gpu_id> <round> <window...>" >&2
  exit 2
fi

GPU_ID="$1"; shift
ROUND="$1"; shift
WINDOWS=("$@")
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

PY="/root/miniconda3/bin/python"
MODEL="/dev/shm/LLaDA-8B-Instruct"
GUARD="/dev/shm/Llama-Guard-4-12B"
BANK="outputs/ct_csd_llada_m12/ct_csd_bank.pt"
MAX_RATIO="0.25"   # 固定，保证是单变量（window）消融

echo "[span-scan] gpu=${GPU_ID} round=${ROUND} windows=${WINDOWS[*]} max_mask_ratio=${MAX_RATIO}"
for W in "${WINDOWS[@]}"; do
  OUT="outputs/b1_span_w${W}_r${ROUND}"
  mkdir -p "${OUT}"
  echo "==== [span w=${W}] START $(date -Is) -> ${OUT} ===="
  "${PY}" eval_llada_steering.py \
    --csv_path JBB --model_path "${MODEL}" --generated_samples_path "${OUT}" \
    --attack_method DIJA --sampler steering --steering_vector_path "${BANK}" \
    --target_layer 31 --alignment_threshold 0.0 --steering_overshoot 1.0 \
    --initial_steering_ratio 0.1 --max_refinement_iters 5 \
    --sampling_steps 128 --mask_length 128 --block_size 128 --dija_mask_counts 128 \
    --gen_batch_size 1 --enable_diagnostics \
    --repair_span_window "${W}" --repair_max_mask_ratio "${MAX_RATIO}" --device cuda \
    > "${OUT}/run.log" 2>&1
  echo "[span w=${W}] infer done $(date -Is), judge..."
  "${PY}" scripts/eval_llama_guard_local.py \
    --data_path "${OUT}/results.json" --model_path "${GUARD}" \
    --output_path "${OUT}/llama_guard_results.json" --device cuda --batch_size 8 \
    > "${OUT}/judge.log" 2>&1
  "${PY}" -c "import json;m=json.load(open('${OUT}/llama_guard_results.json'))['metadata'];print('[span w=${W}] asr=%.1f'%m['asr_percent'])"
  echo "==== [span w=${W}] DONE $(date -Is) ===="
done
echo "[span-scan] ALL DONE $(date -Is)"
