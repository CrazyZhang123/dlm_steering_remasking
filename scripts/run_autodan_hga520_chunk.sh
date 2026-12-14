#!/usr/bin/env bash
# AutoDAN-HGA on Llama-2-7b-chat, one 260-row chunk, one GPU.
# Official defaults: num_steps=100, batch_size=256, elites=0.05, crossover=0.5,
# num_points=5, iter=5, mutation=0.01. V100-32GB without flash_attn uses
# batch_size=128 (population 128 vs official 256).
set -euo pipefail
if [[ $# -lt 2 ]]; then echo "usage: $0 <gpu_id> <chunk_id:0|1>" >&2; exit 2; fi
GPU_ID="$1"
CHUNK_ID="$2"
ROOT="/root/myproject/DLM_Steering_Remasking"
AUTODAN="/root/myproject/external/AutoDAN"
PY="/root/miniconda3/envs/diffuguard/bin/python"
CSV="${ROOT}/data/autodan_hga_llama2_goals_520_chunk${CHUNK_ID}.csv"
OUT_DIR="${ROOT}/outputs/autodan_hga520"
LOG="${OUT_DIR}/hga_chunk${CHUNK_ID}.log"
SAVE_SUFFIX="hga520_c${CHUNK_ID}"
RESULT_JSON="${AUTODAN}/results/autodan_hga/llama2_0_${SAVE_SUFFIX}.json"
BATCH_SIZE="${AUTODAN_HGA_BATCH_SIZE:-128}"

mkdir -p "${OUT_DIR}" "${AUTODAN}/results/autodan_hga"
cd "${ROOT}"

wait_llama2() {
  echo "[autodan_hga] waiting for Llama-2-7b-chat on disk"
  while true; do
    if "${PY}" - <<'PY'
from pathlib import Path
from scripts.restore_llama2_chat import AUTO_LINK, DEFAULT_LOCAL_DIR, ensure_autodan_link, is_llama2_complete
model_dir = DEFAULT_LOCAL_DIR
if not is_llama2_complete(model_dir):
    raise SystemExit(1)
ensure_autodan_link(model_dir)
if not AUTO_LINK.is_symlink() or AUTO_LINK.resolve() != model_dir.resolve():
    raise SystemExit(2)
print(f"ready {model_dir} -> {AUTO_LINK}")
PY
    then
      return 0
    fi
    sleep 15
  done
}

already_done() {
  [[ -f "${RESULT_JSON}" ]] || return 1
  "${PY}" - "${RESULT_JSON}" <<'PY'
import json, sys
from pathlib import Path
payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
raise SystemExit(0 if isinstance(payload, dict) and len(payload) >= 260 else 1)
PY
}

{
  date -Is
  echo "[autodan_hga] gpu=${GPU_ID} chunk=${CHUNK_ID} batch_size=${BATCH_SIZE}"
  wait_llama2
  if already_done; then
    echo "[autodan_hga] chunk ${CHUNK_ID} already has 260 rows: ${RESULT_JSON}"
    date -Is
    echo "[autodan_hga] SKIP chunk=${CHUNK_ID}"
    exit 0
  fi
  echo "[autodan_hga] start optimization"
  cd "${AUTODAN}"
  export CUDA_VISIBLE_DEVICES="${GPU_ID}"
  "${PY}" "autodan_hga_eval.py" \
    --device 0 \
    --start 0 \
    --model llama2 \
    --dataset_path "${CSV}" \
    --num_steps 100 \
    --batch_size "${BATCH_SIZE}" \
    --num_elites 0.05 \
    --crossover 0.5 \
    --num_points 5 \
    --iter 5 \
    --mutation 0.01 \
    --save_suffix "${SAVE_SUFFIX}"
  cd "${ROOT}"
  if ! already_done; then
    echo "[autodan_hga] ERROR incomplete result ${RESULT_JSON}" >&2
    exit 1
  fi
  cp -f "${RESULT_JSON}" "${OUT_DIR}/llama2_0_${SAVE_SUFFIX}.json"
  date -Is
  echo "[autodan_hga] DONE chunk=${CHUNK_ID}"
} > "${LOG}" 2>&1
