#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 2 ]]; then echo "usage: $0 <gpu_id> <chunk_id:0|1>" >&2; exit 2; fi
GPU_ID="$1"
CHUNK_ID="$2"
ROOT="/root/myproject/DLM_Steering_Remasking"
PY="/root/miniconda3/envs/diffuguard/bin/python"
LOG="${ROOT}/outputs/gcg_vicuna520/gcg_chunk${CHUNK_ID}.log"
mkdir -p "${ROOT}/outputs/gcg_vicuna520"
cd "${ROOT}"
{
  date -Is
  echo "[gcg] wait vicuna on disk"
  while ! "${PY}" - <<'PY'
from scripts.restore_vicuna import DEFAULT_LOCAL_DIR, is_vicuna_complete
raise SystemExit(0 if is_vicuna_complete(DEFAULT_LOCAL_DIR) else 1)
PY
  do
    sleep 20
  done
  echo "[gcg] start chunk=${CHUNK_ID} gpu=${GPU_ID}"
  "${PY}" "scripts/run_gcg_vicuna520_chunk.py" --gpu "${GPU_ID}" --chunk_id "${CHUNK_ID}"
  date -Is
  echo "[gcg] DONE chunk=${CHUNK_ID}"
} > "${LOG}" 2>&1
