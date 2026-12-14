#!/usr/bin/env bash
# Restore LLaDA + Llama-Guard to /dev/shm after Llama2 disk download finishes.
set -euo pipefail
ROOT="/root/myproject/DLM_Steering_Remasking"
PY="/root/miniconda3/envs/diffuguard/bin/python"
LOG="${ROOT}/outputs/autodan_hga520/restore_eval_models.log"
mkdir -p "${ROOT}/outputs/autodan_hga520"
cd "${ROOT}"
{
  date -Is
  echo "[restore_eval] wait Llama2 complete so NIC is free"
  while ! "${PY}" - <<'PY'
from scripts.restore_llama2_chat import DEFAULT_LOCAL_DIR, is_llama2_complete
raise SystemExit(0 if is_llama2_complete(DEFAULT_LOCAL_DIR) else 1)
PY
  do
    sleep 15
  done
  echo "[restore_eval] restoring LLaDA to /dev/shm"
  "${PY}" "scripts/restore_llada_model.py" --max_workers 4
  echo "[restore_eval] restoring Llama-Guard to /dev/shm"
  "${PY}" "scripts/restore_llama_guard_model.py" --max_workers 4
  date -Is
  echo "[restore_eval] DONE"
} > "${LOG}" 2>&1
