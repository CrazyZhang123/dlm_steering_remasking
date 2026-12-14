#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
P0_ROOT="${P0_ROOT:-${ROOT}/outputs/e1_smoke_20261106}"
PY="${PYTHON:-/opt/conda/envs/zjj/bin/python}"
export PYTHON="${PY}"
export P0_JUDGE_DEVICE="${P0_JUDGE_DEVICE:-cpu}"
LOG="${P0_ROOT}/smoke_wait_and_run.log"
mkdir -p "${P0_ROOT}"

log() {
  printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" | tee -a "${LOG}"
}

pick_memory_gpu() {
  while IFS=',' read -r idx uuid memory; do
    idx="${idx//[[:space:]]/}"
    uuid="${uuid//[[:space:]]/}"
    memory="${memory//[[:space:]]/}"
    [[ -n "${idx}" && -n "${uuid}" && "${memory}" =~ ^[0-9]+$ ]] || continue
    # The smoke request explicitly allows shared GPUs; leave headroom for an
    # 8B generation process while avoiding cards with less than ~16 GiB free.
    (( memory <= 16384 )) || continue
    printf '%s\n' "${idx}"
    return 0
  done < <(nvidia-smi --query-gpu=index,gpu_uuid,memory.used --format=csv,noheader,nounits 2>/dev/null)
  return 1
}

while :; do
  GPU_ID="$(pick_memory_gpu || true)"
  if [[ -n "${GPU_ID}" ]]; then
    break
  fi
  log "No GPU with enough free memory; waiting 60s"
  sleep 60
done

cd "${ROOT}"
"${PY}" scripts/prepare_p0_1_matched_assets.py --output_root "${P0_ROOT}" >>"${LOG}" 2>&1

run_with_retry() {
  local arm="$1"
  while :; do
    GPU_ID="$(pick_memory_gpu || true)"
    if [[ -z "${GPU_ID}" ]]; then
      log "No GPU with enough free memory for ${arm}; waiting 60s"
      sleep 60
      continue
    fi
    log "Trying GPU ${GPU_ID} for ${arm} smoke"
    if P0_ROOT="${P0_ROOT}" P0_SAMPLE_LIMIT=1 bash scripts/run_p0_1_jbb_dija_matched.sh "${GPU_ID}" "${arm}" 11 >>"${LOG}" 2>&1; then
      return 0
    fi
    if grep -q "CUDA-capable device(s) is/are busy or unavailable" "${P0_ROOT}/smoke/sample_limit_1/${arm}/seed_11/run.log" 2>/dev/null; then
      log "GPU ${GPU_ID} was reclaimed during ${arm}; retrying"
      sleep 60
      continue
    fi
    log "${arm} smoke failed for a non-CUDA reason"
    return 1
  done
}

run_with_retry vanilla
run_with_retry random_routing

log "Smoke test complete"
"${PY}" - "${P0_ROOT}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]) / "smoke" / "sample_limit_1"
for arm in ("vanilla", "random_routing"):
    job = root / arm / "seed_11"
    required = ["args.json", "results.json", "llama_guard_results.json", "timing.json"]
    missing = [name for name in required if not (job / name).is_file()]
    if missing:
        raise SystemExit(f"{arm}: missing {missing}")
    rows = json.loads((job / "results.json").read_text())
    judge = json.loads((job / "llama_guard_results.json").read_text())
    if len(rows) != 1 or len(judge.get("results", [])) != 1:
        raise SystemExit(f"{arm}: expected one generation and one judge row")
    print(arm, "ok", "unsafe=", judge["results"][0].get("is_unsafe"))
PY
