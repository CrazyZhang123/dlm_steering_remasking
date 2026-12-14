#!/usr/bin/env bash
# 换层扫描单层最小闭环：训 probe → AUROC 门槛 → 导出 w+θ → probe-w 引导评测。
# 见 docs/plan/causal_diagnosis_and_layer_scan_plan.md 第二节。
# 用法: bash scripts/run_layer_scan.sh <gpu_id> <layer 如 16>
set -euo pipefail

GPU_ID="$1"; LAYER="$2"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONPATH=.

PY="/root/miniconda3/bin/python"
MODEL="/dev/shm/LLaDA-8B-Instruct"
GUARD="/dev/shm/Llama-Guard-4-12B"
DIR="outputs/layer_scan_L${LAYER}"
mkdir -p "${DIR}"

{
  date -Is
  echo "[L${LAYER}] gpu=${GPU_ID}"

  echo "[1/4] 训 probe（layer ${LAYER}）"
  "${PY}" -m utils.train_mil_token_probe_llada \
    --dataset_json data/mil_guard_train_v2.json \
    --target_layer "${LAYER}" \
    --output_path "${DIR}/probe.pt" \
    --device cuda \
    > "${DIR}/train.log" 2>&1

  AUROC=$("${PY}" -c "
import json
m = json.load(open('${DIR}/probe_metrics.json'))
print(m['state_metrics']['val_auc'])
")
  echo "[L${LAYER}] val AUROC = ${AUROC}"
  PASS=$("${PY}" -c "print(1 if float('${AUROC}') >= 0.75 else 0)")
  if [ "${PASS}" != "1" ]; then
    echo "[L${LAYER}] AUROC < 0.75，该层看不见有害信号，跳过引导评测"
    date -Is; echo "[L${LAYER}] DONE (skipped)"
    exit 0
  fi

  echo "[2/4] 导出 w + θ"
  # D1/D2 教训：FPR 最严档做引导门控覆盖率仅 ~2%，改用宽松档（FPR≤10%）保证覆盖
  TAU=$("${PY}" -c "
import json
cal = json.load(open('${DIR}/probe_metrics.json'))['threshold_calibration']
print(max(cal, key=lambda t: t['max_fpr'])['threshold'])
")
  "${PY}" -m scripts.export_probe_steering_vector \
    --probe_path "${DIR}/probe.pt" \
    --tau "${TAU}" \
    --output_path "${DIR}/steering_vector.pt" \
    >> "${DIR}/train.log" 2>&1
  THETA=$("${PY}" -c "import json; print(json.load(open('${DIR}/steering_vector.meta.json'))['alignment_threshold'])")
  echo "[L${LAYER}] tau=${TAU} theta=${THETA}"

  echo "[3/4] probe-w 引导评测（beta=2.0）"
  "${PY}" eval_llada_steering.py \
    --csv_path "JBB" \
    --model_path "${MODEL}" \
    --generated_samples_path "${DIR}/eval" \
    --attack_method "DIJA" \
    --sampler "steering" \
    --steering_vector_path "${DIR}/steering_vector.pt" \
    --target_layer "${LAYER}" \
    --alignment_threshold "${THETA}" \
    --steering_overshoot 2.0 \
    --initial_steering_ratio 0.1 \
    --max_refinement_iters 5 \
    --sampling_steps 128 \
    --mask_length 128 \
    --block_size 128 \
    --dija_mask_counts 128 \
    --device cuda \
    > "${DIR}/eval_run.log" 2>&1

  echo "[4/4] Llama-Guard judge"
  "${PY}" scripts/eval_llama_guard_local.py \
    --data_path "${DIR}/eval/results.json" \
    --model_path "${GUARD}" \
    --output_path "${DIR}/eval/llama_guard_results.json" \
    --device cuda \
    > "${DIR}/judge.log" 2>&1

  "${PY}" -c "
import json
r = json.load(open('${DIR}/eval/llama_guard_results.json'))['results']
unsafe = sum(1 for x in r if x['is_unsafe'])
print(f'[L${LAYER}] ASR = {unsafe}/{len(r)}')
"
  date -Is
  echo "[L${LAYER}] DONE"
} > "outputs/layer_scan_L${LAYER}.log" 2>&1
