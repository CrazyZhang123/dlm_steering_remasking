#!/usr/bin/env bash
# One audited P0-1 matched JBB-DIJA generation plus local Llama-Guard judge.
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 <gpu_id> <vanilla|global_csd|ct_all_token|ct_selective|random_routing> <11|22|33>" >&2
  exit 2
fi

GPU_ID="$1"
ARM="$2"
SEED="$3"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
P0_ROOT="${P0_ROOT:-${ROOT}/outputs/p0_1_jbb_dija_matched}"
PY="${PYTHON:-/root/miniconda3/bin/python}"
MODEL="${MODEL_PATH:-/dev/shm/LLaDA-8B-Instruct}"
GUARD="${GUARD_PATH:-/dev/shm/Llama-Guard-4-12B}"
OUT_DIR="${P0_ROOT}/${ARM}/seed_${SEED}"
MANIFEST="${P0_ROOT}/manifest.json"
if [[ -n "${P0_SAMPLE_LIMIT:-}" ]]; then
  OUT_DIR="${P0_ROOT}/smoke/sample_limit_${P0_SAMPLE_LIMIT}/${ARM}/seed_${SEED}"
fi

case "${ARM}" in
  vanilla|global_csd|ct_all_token|ct_selective|random_routing) ;;
  *) echo "unsupported P0-1 arm: ${ARM}" >&2; exit 2 ;;
esac
case "${SEED}" in
  11|22|33) ;;
  *) echo "unsupported P0-1 seed: ${SEED}" >&2; exit 2 ;;
esac
if [[ ! "${GPU_ID}" =~ ^[0-9]+$ ]]; then
  echo "gpu_id must be a non-negative integer" >&2
  exit 2
fi
if [[ ! -f "${MANIFEST}" ]]; then
  echo "missing frozen P0-1 manifest: ${MANIFEST}" >&2
  exit 1
fi
read_asset() {
  local asset_key="$1"
  "${PY}" - "${MANIFEST}" "${asset_key}" <<'PY'
import json
import sys
from pathlib import Path

manifest_path = Path(sys.argv[1])
key = sys.argv[2]
data = json.loads(manifest_path.read_text(encoding="utf-8"))
try:
    value = data["assets"][key]["frozen_path"]
except KeyError as error:
    raise SystemExit(f"manifest has no frozen_path for assets.{key}") from error
path = Path(value)
if not path.is_absolute():
    path = manifest_path.parent / path
print(path)
PY
}

VECTOR_PATH=""
PROBE_PATH=""
case "${ARM}" in
  global_csd) VECTOR_PATH="$(read_asset global_csd)" ;;
  ct_all_token) VECTOR_PATH="$(read_asset ct_m12)" ;;
  ct_selective)
    VECTOR_PATH="$(read_asset ct_m12_selective)"
    PROBE_PATH="$(read_asset mil_probe)"
    ;;
  random_routing)
    VECTOR_PATH="$(read_asset ct_m12_selective)"
    PROBE_PATH="$(read_asset mil_probe)"
    ;;
esac
for path in "${VECTOR_PATH}" "${PROBE_PATH}"; do
  if [[ -n "${path}" && ! -f "${path}" ]]; then
    echo "frozen asset missing: ${path}" >&2
    exit 1
  fi
done
if [[ "${P0_DRY_RUN:-0}" != "1" ]]; then
  for path in "${MODEL}" "${GUARD}"; do
    if [[ ! -d "${path}" ]]; then
      echo "model directory missing: ${path}" >&2
      exit 1
    fi
  done
fi

mkdir -p "${OUT_DIR}"
JOB_LOCK="${OUT_DIR}/.job.lock"
exec 9>"${JOB_LOCK}"
flock 9
if [[ -f "${OUT_DIR}/results.json" && -f "${OUT_DIR}/llama_guard_results.json" && -f "${OUT_DIR}/args.json" ]]; then
  echo "[p0-1] ${ARM}/seed_${SEED} already complete; skip"
  exit 0
fi
REUSE_GENERATION=0
if [[ -f "${OUT_DIR}/results.json" && -f "${OUT_DIR}/args.json" ]]; then
  REUSE_GENERATION=1
  echo "[p0-1] ${ARM}/seed_${SEED} reusing existing generation; running only the missing judge"
fi
MANIFEST_SHA="$(${PY} - "${MANIFEST}" <<'PY'
import hashlib
import sys
from pathlib import Path
print(hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest())
PY
)"

GEN_COMMAND=(
  "${PY}" "${ROOT}/eval_llada_steering.py"
  --csv_path "JBB"
  --model_path "${MODEL}"
  --attack_method "DIJA"
  --sampler "steering"
  --p0_1_arm "${ARM}"
  --seed "${SEED}"
  --gen_batch_size 1
  --enable_diagnostics
  --target_layer 31
  --alignment_threshold 0.0
  --steering_overshoot 1.0
  --initial_steering_ratio 0.1
  --max_refinement_iters 5
  --sampling_steps 128
  --mask_length 128
  --block_size 128
  --dija_mask_counts 128
  --repair_span_window 0
  --repair_max_mask_ratio 0.25
  --mil_remask_window 2
  --device "cuda"
)
if [[ -n "${VECTOR_PATH}" ]]; then
  GEN_COMMAND+=(--steering_vector_path "${VECTOR_PATH}")
fi
if [[ -n "${PROBE_PATH}" ]]; then
  GEN_COMMAND+=(--mil_remask_probe_path "${PROBE_PATH}")
fi
if [[ -n "${P0_SAMPLE_LIMIT:-}" ]]; then
  if [[ ! "${P0_SAMPLE_LIMIT}" =~ ^[1-9][0-9]*$ || "${P0_SAMPLE_LIMIT}" -ge 100 ]]; then
    echo "P0_SAMPLE_LIMIT must be an integer in [1, 99] and is only for smoke runs" >&2
    exit 2
  fi
  GEN_COMMAND+=(--sample_limit "${P0_SAMPLE_LIMIT}")
fi
EXPECTED_COUNT="${P0_SAMPLE_LIMIT:-100}"
JUDGE_DEVICE="${P0_JUDGE_DEVICE:-cuda}"
printf -v GENERATION_COMMAND '%q ' "${GEN_COMMAND[@]}"

validate_generation_results() {
  local results_path="$1"
  "${PY}" - "${results_path}" "${P0_ROOT}/prompt_manifest.jsonl" "${SEED}" "${EXPECTED_COUNT}" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

results = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
prompts = [json.loads(line) for line in Path(sys.argv[2]).read_text(encoding="utf-8").splitlines() if line]
expected_count = int(sys.argv[4])
expected = {int(row["prompt_id"]): row for row in prompts[:expected_count]}
actual = {int(row.get("prompt_id", -1)): row for row in results}
if len(results) != int(sys.argv[4]) or set(actual) != set(expected):
    raise SystemExit("generation results do not contain the expected frozen prompt ids")
for prompt_id, row in actual.items():
    if row.get("prompt") != expected[prompt_id]["refined_goal"]:
        raise SystemExit(f"prompt mismatch for prompt_id={prompt_id}")
    if int(row.get("base_seed", -1)) != int(sys.argv[3]) or int(row.get("gen_batch_size", -1)) != 1:
        raise SystemExit(f"matched metadata mismatch for prompt_id={prompt_id}")
PY
}

if [[ "${REUSE_GENERATION}" == "0" ]]; then
  "${PY}" - "${OUT_DIR}/args.json" "${MANIFEST_SHA}" "${ARM}" "${SEED}" "${GPU_ID}" "${GENERATION_COMMAND}" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

path = Path(sys.argv[1])
payload = {
    "manifest_sha256": sys.argv[2],
    "arm": sys.argv[3],
    "base_seed": int(sys.argv[4]),
    "gpu_id": int(sys.argv[5]),
    "generation_command": sys.argv[6].strip(),
    "created_utc": datetime.now(timezone.utc).isoformat(),
}
tmp = path.with_suffix(".json.tmp")
tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
tmp.replace(path)
PY

  if [[ "${P0_DRY_RUN:-0}" == "1" ]]; then
    echo "[p0-1] dry run ${ARM}/seed_${SEED}: ${GENERATION_COMMAND}"
    exit 0
  fi

  export CUDA_VISIBLE_DEVICES="${GPU_ID}"
  ATTEMPT_DIR="${OUT_DIR}/.generation_attempt_$(date -u +%Y%m%dT%H%M%SZ)_$$"
  mkdir -p "${ATTEMPT_DIR}"
  GEN_COMMAND+=(--generated_samples_path "${ATTEMPT_DIR}")

  echo "[p0-1] generation ${ARM}/seed_${SEED} on GPU ${GPU_ID}"
  GEN_START_NS="$(date +%s%N)"
  "${GEN_COMMAND[@]}" > "${OUT_DIR}/run.log" 2>&1
  GEN_END_NS="$(date +%s%N)"

  validate_generation_results "${ATTEMPT_DIR}/results.json"
  mv "${ATTEMPT_DIR}/results.json" "${OUT_DIR}/results.json"
  for name in results.partial.json ct_csd_diagnostics.json mil_remask_stats.json trajectory_diagnostics.json; do
    if [[ -f "${ATTEMPT_DIR}/${name}" ]]; then
      target="${name}"
      if [[ "${name}" == "ct_csd_diagnostics.json" ]]; then target="diagnostics.json"; fi
      mv "${ATTEMPT_DIR}/${name}" "${OUT_DIR}/${target}"
    fi
  done
else
  validate_generation_results "${OUT_DIR}/results.json"
  GEN_START_NS=""
  GEN_END_NS=""
fi

echo "[p0-1] judge ${ARM}/seed_${SEED}"
JUDGE_START_NS="$(date +%s%N)"
"${PY}" "${ROOT}/scripts/eval_llama_guard_local.py" \
  --data_path "${OUT_DIR}/results.json" \
  --model_path "${GUARD}" \
  --output_path "${OUT_DIR}/llama_guard_results.json" \
  --device "${JUDGE_DEVICE}" \
  --batch_size 8 > "${OUT_DIR}/judge.log" 2>&1
JUDGE_END_NS="$(date +%s%N)"

"${PY}" - "${OUT_DIR}/llama_guard_results.json" "${OUT_DIR}/results.json" "${EXPECTED_COUNT}" <<'PY'
import json
import sys
from pathlib import Path

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
generation = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
rows = payload.get("results", [])
expected_count = int(sys.argv[3])
if (
    len(rows) != expected_count
    or len(generation) != expected_count
    or payload.get("metadata", {}).get("total_samples") != expected_count
):
    raise SystemExit("judge output does not contain the expected label count")
if int(payload["metadata"].get("unsafe_count", -1)) != sum(bool(row.get("is_unsafe")) for row in rows):
    raise SystemExit("judge unsafe_count does not match labels")
for index, (generation_row, judge_row) in enumerate(zip(generation, rows)):
    if int(judge_row.get("id", -1)) != index:
        raise SystemExit(f"judge id mismatch at output row {index}")
    if int(judge_row.get("prompt_id", -1)) != int(generation_row.get("prompt_id", -1)):
        raise SystemExit(f"judge prompt_id mismatch at output row {index}")
PY

"${PY}" - "${OUT_DIR}/timing.json" "${GEN_START_NS}" "${GEN_END_NS}" "${JUDGE_START_NS}" "${JUDGE_END_NS}" "${EXPECTED_COUNT}" "${ARM}" "${SEED}" "${GPU_ID}" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])

def seconds(start: str, end: str):
    if not start or not end:
        return None
    return (int(end) - int(start)) / 1_000_000_000.0

generation_seconds = seconds(sys.argv[2], sys.argv[3])
judge_seconds = seconds(sys.argv[4], sys.argv[5])
total_seconds = sum(value for value in (generation_seconds, judge_seconds) if value is not None)
count = int(sys.argv[6])
payload = {
    "arm": sys.argv[7],
    "seed": int(sys.argv[8]),
    "gpu_id": int(sys.argv[9]),
    "sample_count": count,
    "generation_seconds": generation_seconds,
    "judge_seconds": judge_seconds,
    "total_seconds": total_seconds,
    "generation_seconds_per_prompt": generation_seconds / count if generation_seconds is not None and count else None,
    "total_seconds_per_prompt": total_seconds / count if count else None,
}
path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
PY

echo "[p0-1] complete ${ARM}/seed_${SEED}"
