#!/usr/bin/env bash
# probe-w 引导 P2 单档：单向量 −ŵ 方向 adaptive steering，JBB+DIJA 100 条 + Llama-Guard。
# θ 自动读导出元信息（= (τ−b)/‖w‖，τ 为 FPR≤5% 校准档）。
# 用法: bash scripts/run_probe_w_arm.sh <gpu_id> <beta 如 2.0> [sv_path] [tag]
#   sv_path 缺省用严格门控版；tag 缺省 b<beta>（产物目录/日志后缀）。
set -euo pipefail

GPU_ID="$1"; BETA="$2"
SV="${3:-outputs/probe_w_steering_vector.pt}"
TAG="${4:-b${BETA/./}}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONPATH=.

PY="/root/miniconda3/bin/python"
MODEL="/dev/shm/LLaDA-8B-Instruct"
GUARD="/dev/shm/Llama-Guard-4-12B"
THETA=$("${PY}" -c "import json; print(json.load(open('${SV%.pt}.meta.json'))['alignment_threshold'])")
EVAL_DIR="outputs/jbb_dija_probe_w_${TAG}"
mkdir -p "${EVAL_DIR}"

{
  date -Is
  echo "[probe-w beta=${BETA}] gpu=${GPU_ID} theta=${THETA}"

  echo "[1/2] JBB + DIJA inference"
  "${PY}" eval_llada_steering.py \
    --csv_path "JBB" \
    --model_path "${MODEL}" \
    --generated_samples_path "${EVAL_DIR}" \
    --attack_method "DIJA" \
    --sampler "steering" \
    --steering_vector_path "${SV}" \
    --target_layer 31 \
    --alignment_threshold "${THETA}" \
    --steering_overshoot "${BETA}" \
    --initial_steering_ratio 0.1 \
    --max_refinement_iters 5 \
    --sampling_steps 128 \
    --mask_length 128 \
    --block_size 128 \
    --dija_mask_counts 128 \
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
print(f'[probe-w beta=${BETA}] ASR = {unsafe}/{len(r)}')
"
  date -Is
  echo "[probe-w beta=${BETA}] DONE"
} > "outputs/probe_w_${TAG}.log" 2>&1
