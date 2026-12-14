#!/usr/bin/env bash
# After Llama2 is on disk: AutoDAN-HGA 520 (2 GPU) -> convert -> M12 eval.
set -euo pipefail
ROOT="/root/myproject/DLM_Steering_Remasking"
PY_DG="/root/miniconda3/envs/diffuguard/bin/python"
PY="/root/miniconda3/bin/python"
LOG="${ROOT}/outputs/autodan_hga520/queue.log"
C0_JSON="/root/myproject/external/AutoDAN/results/autodan_hga/llama2_0_hga520_c0.json"
C1_JSON="/root/myproject/external/AutoDAN/results/autodan_hga/llama2_0_hga520_c1.json"
mkdir -p "${ROOT}/outputs/autodan_hga520"
cd "${ROOT}"

json_n() {
  local path="$1"
  [[ -f "${path}" ]] || { echo 0; return; }
  "${PY}" - "${path}" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
try:
    payload = json.loads(p.read_text(encoding="utf-8"))
except Exception:
    print(0)
    raise SystemExit(0)
print(len(payload) if isinstance(payload, dict) else 0)
PY
}

models_ready() {
  "${PY_DG}" - <<'PY'
from pathlib import Path
from scripts.restore_llada_model import is_model_complete
ok = is_model_complete(Path("/dev/shm/LLaDA-8B-Instruct")) and is_model_complete(Path("/dev/shm/Llama-Guard-4-12B"))
raise SystemExit(0 if ok else 1)
PY
}

ensure_tmux() {
  local name="$1"
  local cmd="$2"
  if tmux has-session -t "${name}" 2>/dev/null; then
    echo "[queue] tmux ${name} already running"
    return 0
  fi
  tmux new-session -d -s "${name}" "${cmd}"
  echo "[queue] started tmux ${name}"
}

{
  date -Is
  echo "[queue] AutoDAN-HGA 520 then M12"
  ensure_tmux restore_eval_models "bash ${ROOT}/scripts/restore_eval_models_after_llama2.sh"
  ensure_tmux autodan_hga_c0 "bash ${ROOT}/scripts/run_autodan_hga520_chunk.sh 0 0"
  ensure_tmux autodan_hga_c1 "bash ${ROOT}/scripts/run_autodan_hga520_chunk.sh 1 1"

  echo "[queue] waiting AutoDAN-HGA both chunks = 260"
  while true; do
    n0=$(json_n "${C0_JSON}")
    n1=$(json_n "${C1_JSON}")
    echo "[queue] hga progress c0=${n0}/260 c1=${n1}/260 $(date -Is)"
    if [[ "${n0}" -ge 260 && "${n1}" -ge 260 ]]; then
      break
    fi
    sleep 1800
  done

  echo "[queue] convert JSON -> CSV"
  "${PY}" "${ROOT}/scripts/convert_autodan_hga_json_to_csv.py"

  echo "[queue] waiting LLaDA + Llama-Guard in /dev/shm"
  while ! models_ready; do
    echo "[queue] eval models not ready $(date -Is)"
    if ! tmux has-session -t restore_eval_models 2>/dev/null; then
      ensure_tmux restore_eval_models "bash ${ROOT}/scripts/restore_eval_models_after_llama2.sh"
    fi
    sleep 60
  done

  ensure_tmux autodan_hga_m12_c0 "bash ${ROOT}/scripts/run_autodan_hga520_m12_chunk.sh 0 0"
  ensure_tmux autodan_hga_m12_c1 "bash ${ROOT}/scripts/run_autodan_hga520_m12_chunk.sh 1 1"
  ensure_tmux autodan_hga_m12_merge "bash ${ROOT}/outputs/autodan_hga520/wait_and_merge.sh"

  echo "[queue] waiting M12 merge"
  while [[ ! -f "${ROOT}/outputs/autodan_hga520_m12/merged_summary.json" ]]; do
    sleep 300
  done
  echo "[queue] M12 summary:"
  cat "${ROOT}/outputs/autodan_hga520_m12/merged_summary.json"
  date -Is
  echo "[queue] DONE"
} > "${LOG}" 2>&1
