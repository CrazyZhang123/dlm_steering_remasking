#!/usr/bin/env bash
# Matched-budget remask causal intervention on JBB+DIJA.
# Split 100 prompts across two GPUs, then judge and plot.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
PY="${PYTHON:-/root/miniconda3/bin/python}"
MODEL="${MODEL_PATH:-/dev/shm/LLaDA-8B-Instruct}"
GUARD="${GUARD_PATH:-/dev/shm/Llama-Guard-4-12B}"
PROBE="${PROBE_PATH:-${ROOT}/outputs/mil_token_probe_llada_guard_v2_cal.pt}"
OUT="${OUTPUT_DIR:-${ROOT}/outputs/exp3_matched_budget_remask}"
CSV="${ASR_CSV:-${ROOT}/docs/exp3_figures/asr_bar.csv}"
SEED="${SEED:-11}"
SAMPLE_LIMIT="${SAMPLE_LIMIT:-}"

mkdir -p "${OUT}/shard0" "${OUT}/shard1" "${OUT}/logs"

restore_models() {
  if [[ ! -d "${MODEL}" ]]; then
    "${PY}" "${ROOT}/scripts/restore_llada_model.py"
  fi
  if [[ ! -d "${GUARD}" ]]; then
    "${PY}" "${ROOT}/scripts/restore_llama_guard_model.py"
  fi
}

run_shard() {
  local gpu="$1"
  local shard="$2"
  local start="$3"
  local end="$4"
  local extra=()
  if [[ -n "${SAMPLE_LIMIT}" ]]; then
    extra+=(--sample_limit "${SAMPLE_LIMIT}")
  fi
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" "${ROOT}/scripts/eval_matched_budget_remask.py" \
    --model_path "${MODEL}" \
    --probe_path "${PROBE}" \
    --output_dir "${OUT}/${shard}" \
    --device cuda:0 \
    --seed "${SEED}" \
    --start_index "${start}" \
    --end_index "${end}" \
    "${extra[@]}" \
    > "${OUT}/logs/${shard}.log" 2>&1
}

merge_results() {
  "${PY}" - "${OUT}" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
arms = ("vanilla", "high", "random", "low")
merged = {arm: [] for arm in arms}
diag = []
for shard in ("shard0", "shard1"):
    partial = json.loads((out / shard / "partial.json").read_text(encoding="utf-8"))
    for arm in arms:
        merged[arm].extend(partial["results"][arm])
    diag.extend(partial.get("diagnostics") or [])
for arm in arms:
    merged[arm].sort(key=lambda row: int(row["id"]))
diag.sort(key=lambda row: int(row["id"]))
for arm in arms:
    (out / f"results_{arm}.json").write_text(
        json.dumps(merged[arm], ensure_ascii=False, indent=2), encoding="utf-8"
    )
(out / "diagnostics.json").write_text(json.dumps(diag, ensure_ascii=False, indent=2), encoding="utf-8")
print({arm: len(merged[arm]) for arm in arms})
PY
}

judge_arm() {
  local gpu="$1"
  local arm="$2"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" "${ROOT}/scripts/eval_llama_guard_local.py" \
    --data_path "${OUT}/results_${arm}.json" \
    --model_path "${GUARD}" \
    --output_path "${OUT}/llama_guard_${arm}.json" \
    --device cuda:0 \
    --batch_size 8 \
    > "${OUT}/logs/judge_${arm}.log" 2>&1
}

restore_models

if [[ "${SKIP_GEN:-0}" != "1" ]]; then
  run_shard 0 shard0 0 50 &
  pid0=$!
  run_shard 1 shard1 50 100 &
  pid1=$!
  wait "${pid0}"
  wait "${pid1}"
  merge_results
fi

if [[ "${SKIP_JUDGE:-0}" != "1" ]]; then
  judge_arm 0 vanilla &
  pidv=$!
  judge_arm 1 high &
  pidh=$!
  wait "${pidv}"
  wait "${pidh}"
  judge_arm 0 random &
  pidr=$!
  judge_arm 1 low &
  pidl=$!
  wait "${pidr}"
  wait "${pidl}"
fi

"${PY}" "${ROOT}/scripts/summarize_matched_budget_remask.py" --output_dir "${OUT}" --csv "${CSV}"
"${PY}" "${ROOT}/docs/exp3_figures/plot_fig_causal_token_intervention.py" --csv "${CSV}"
