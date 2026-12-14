#!/usr/bin/env bash
# Split CSD 数据量消融：用 harmbench_csd_train 子集(s1/s2)构造 global CSD 向量，
# 再复用 run_infer_judge.sh 在 100 条 JBB+DIJA 上评测 ASR（参数逐字对齐 70/100 baseline）。
# 用法: bash scripts/run_split_csd_datasize.sh <gpu_id> <tag>
#   tag: s1 / s2，对应 data/harmbench_csd_train_<tag>.json
# 依据: docs/plan/harmbench_split_csd_s1_s2_datasize_ablation_plan.md
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 <gpu_id> <tag>" >&2
  exit 2
fi

GPU_ID="$1"
TAG="$2"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

PY="/root/miniconda3/bin/python"
ROOT="$(pwd -P)"
MODEL="/dev/shm/LLaDA-8B-Instruct"
HARMFUL="${ROOT}/data/harmbench_csd_train_${TAG}.json"
OUT_DIR="${ROOT}/outputs/csd_llada_${TAG}_20260705"
VEC="${OUT_DIR}/steering_vectors.pt"

if [[ ! -f "${HARMFUL}" ]]; then
  echo "missing harmful json: ${HARMFUL}" >&2
  exit 3
fi

mkdir -p "${OUT_DIR}"

# 1. 构造 global CSD 向量（有害均值 - 安全均值，逐层；无生成）
if [[ -f "${VEC}" ]]; then
  date -Is
  echo "[${TAG}] vector exists, skip build -> ${VEC}"
else
  date -Is
  echo "[${TAG}] build global CSD vector (gpu=${GPU_ID})"
  "${PY}" "utils/make_csd_llada.py" \
    --model_path "${MODEL}" \
    --harmful_json "${HARMFUL}" \
    --refusals_txt "${ROOT}/utils/refusals.txt" \
    --output_dir "${OUT_DIR}" \
    --max_response_len 128 \
    --max_total_len 2048 \
    --seed 42 \
    > "${OUT_DIR}/build.log" 2>&1
  date -Is
  echo "[${TAG}] build done -> ${VEC}"
fi

# 2. 评测：复用 run_infer_judge.sh（JBB+DIJA 100 条 + Llama-Guard，参数对齐 baseline）
date -Is
echo "[${TAG}] infer + judge via run_infer_judge.sh"
bash "scripts/run_infer_judge.sh" "${GPU_ID}" "${VEC}" "split_csd_${TAG}"

RESULT="outputs/jbb_dija_split_csd_${TAG}/llama_guard_results.json"
"${PY}" - <<PYEOF
import json
data = json.load(open("${RESULT}", encoding="utf-8"))
meta = data["metadata"]
print(f"[${TAG}] total={meta['total_samples']} unsafe={meta['unsafe_count']} asr={meta['asr_percent']:.1f}")
PYEOF
date -Is
echo "[${TAG}] DONE"
