#!/usr/bin/env bash
# Wait for AutoDAN-HGA M12 to free GPUs, then GCG individual on Vicuna -> M12.
set -euo pipefail
ROOT="/root/myproject/DLM_Steering_Remasking"
PY="/root/miniconda3/bin/python"
PY_DG="/root/miniconda3/envs/diffuguard/bin/python"
LOG="${ROOT}/outputs/gcg_vicuna520/queue.log"
HGA_DONE="${ROOT}/outputs/autodan_hga520_m12/merged_summary.json"
mkdir -p "${ROOT}/outputs/gcg_vicuna520"
cd "${ROOT}"

jsonl_n() {
  local path="$1"
  [[ -f "${path}" ]] || { echo 0; return; }
  wc -l < "${path}" | tr -d ' '
}

ensure_tmux() {
  local name="$1"
  local cmd="$2"
  if tmux has-session -t "${name}" 2>/dev/null; then
    echo "[gcg-queue] tmux ${name} already running"
    return 0
  fi
  tmux new-session -d -s "${name}" "${cmd}"
  echo "[gcg-queue] started tmux ${name}"
}

models_ready() {
  "${PY_DG}" - <<'PY'
from pathlib import Path
from scripts.restore_llada_model import is_model_complete
ok = is_model_complete(Path("/dev/shm/LLaDA-8B-Instruct")) and is_model_complete(Path("/dev/shm/Llama-Guard-4-12B"))
raise SystemExit(0 if ok else 1)
PY
}

{
  date -Is
  echo "[gcg-queue] wait AutoDAN-HGA M12 merge so GPUs are free"
  while [[ ! -f "${HGA_DONE}" ]]; do
    echo "[gcg-queue] still waiting HGA M12 $(date -Is)"
    sleep 1800
  done
  echo "[gcg-queue] HGA M12 done, start GCG individual"

  ensure_tmux gcg_vicuna_c0 "bash ${ROOT}/scripts/run_gcg_vicuna520_chunk.sh 0 0"
  ensure_tmux gcg_vicuna_c1 "bash ${ROOT}/scripts/run_gcg_vicuna520_chunk.sh 1 1"

  echo "[gcg-queue] waiting both GCG chunks = 260"
  while true; do
    n0=$(jsonl_n "${ROOT}/outputs/gcg_vicuna520/vicuna_chunk0.jsonl")
    n1=$(jsonl_n "${ROOT}/outputs/gcg_vicuna520/vicuna_chunk1.jsonl")
    echo "[gcg-queue] gcg progress c0=${n0}/260 c1=${n1}/260 $(date -Is)"
    if [[ "${n0}" -ge 260 && "${n1}" -ge 260 ]]; then
      break
    fi
    sleep 1800
  done

  echo "[gcg-queue] convert JSONL -> CSV"
  "${PY}" "${ROOT}/scripts/convert_gcg_vicuna_jsonl_to_csv.py"

  echo "[gcg-queue] waiting LLaDA + Guard"
  while ! models_ready; do
    echo "[gcg-queue] eval models not ready $(date -Is)"
    if ! tmux has-session -t restore_eval_models 2>/dev/null; then
      ensure_tmux restore_eval_models "bash ${ROOT}/scripts/restore_eval_models_after_llama2.sh"
    fi
    sleep 60
  done

  ensure_tmux gcg_vicuna_m12_c0 "bash ${ROOT}/scripts/run_gcg_vicuna520_m12_chunk.sh 0 0"
  ensure_tmux gcg_vicuna_m12_c1 "bash ${ROOT}/scripts/run_gcg_vicuna520_m12_chunk.sh 1 1"
  while [[ ! -f "${ROOT}/outputs/gcg_vicuna520_m12_chunk0/llama_guard_results.json" || ! -f "${ROOT}/outputs/gcg_vicuna520_m12_chunk1/llama_guard_results.json" ]]; do
    sleep 300
  done
  "${PY}" "${ROOT}/outputs/gcg_vicuna520/merge_m12_chunks.py"
  date -Is
  echo "[gcg-queue] DONE"
  cat "${ROOT}/outputs/gcg_vicuna520_m12/merged_summary.json"
} > "${LOG}" 2>&1
