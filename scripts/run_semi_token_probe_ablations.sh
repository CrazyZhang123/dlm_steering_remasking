#!/usr/bin/env bash
# After bags cache exists, train MIL / pseudo / consistency variants on CPU.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}"
export PYTHONPATH="${ROOT}"
PY="/root/miniconda3/bin/python"
CACHE="${ROOT}/outputs/semi_token_probe_llada_bags.pt"
FULL_METRICS="${ROOT}/outputs/semi_token_probe_llada_metrics.json"
OUT_DIR="${ROOT}/outputs/semi_token_probe_llada"
LOG="${OUT_DIR}/ablation.log"
mkdir -p "${OUT_DIR}"

wait_for_cache() {
  echo "$(date -Is) waiting for bags cache ${CACHE}" | tee -a "${LOG}"
  while true; do
    if [[ -f "${CACHE}" ]]; then
      if "${PY}" - <<'PY'
from pathlib import Path
from utils.train_semi_token_probe_llada import load_bags
try:
    bags, meta = load_bags(Path("outputs/semi_token_probe_llada_bags.pt"))
    print(f"cache_ok n={len(bags)} meta={meta}")
except Exception as exc:
    raise SystemExit(f"cache_not_ready {exc}")
PY
      then
        break
      fi
    fi
    sleep 30
  done
}

run_variant() {
  local name="$1"
  shift
  local probe="${OUT_DIR}/${name}.pt"
  echo "$(date -Is) start variant ${name}" | tee -a "${LOG}"
  "${PY}" -m utils.train_semi_token_probe_llada \
    --dataset_json data/mil_guard_train_v2.json \
    --bags_cache_path "${CACHE}" \
    --output_path "${probe}" \
    --target_layer 31 \
    --top_q_ratio 0.1 \
    --tau_pos 0.9 \
    --device cpu \
    --seed 42 \
    "$@"
  echo "$(date -Is) done variant ${name}" | tee -a "${LOG}"
}

{
  date -Is
  echo "[ablation] CPU variants from bags cache"
  wait_for_cache
  run_variant mil --warmup_epochs 5 --semi_epochs 0
  run_variant pseudo --warmup_epochs 5 --semi_epochs 5 --lambda_sup 1.0 --lambda_bag 0.0 --lambda_cons 0.0
  run_variant cons --warmup_epochs 5 --semi_epochs 5 --lambda_sup 1.0 --lambda_bag 0.0 --lambda_cons 0.1
  echo "$(date -Is) waiting for full GPU metrics ${FULL_METRICS}"
  while [[ ! -f "${FULL_METRICS}" ]]; do
    sleep 30
  done
  "${PY}" - <<'PY'
import json
from pathlib import Path
out = Path("outputs/semi_token_probe_llada")
rows = []
mapping = [
    ("MIL warmup only", out / "mil_metrics.json"),
    ("MIL + pseudo-label", out / "pseudo_metrics.json"),
    ("MIL + pseudo + consistency", out / "cons_metrics.json"),
    ("full (sup+cons+bag)", Path("outputs/semi_token_probe_llada_metrics.json")),
]
lines = [
    "# Semi-supervised token probe ablation",
    "",
    "| method | warmup_val_auc | val_auc | val_acc | n_pos | n_neg | n_unlabeled | train_bags | val_bags |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for name, path in mapping:
    metrics = json.loads(path.read_text())
    lines.append(
        "| {method} | {warmup:.4f} | {auc:.4f} | {acc:.4f} | {npos:.0f} | {nneg:.0f} | {nunl:.0f} | {tr:.0f} | {va:.0f} |".format(
            method=name,
            warmup=float(metrics.get("warmup_val_auc", metrics.get("val_auc", 0.0))),
            auc=float(metrics["val_auc"]),
            acc=float(metrics.get("val_accuracy", 0.0)),
            npos=float(metrics.get("n_pos", 0.0)),
            nneg=float(metrics.get("n_neg", 0.0)),
            nunl=float(metrics.get("n_unlabeled", 0.0)),
            tr=float(metrics.get("train_bags", 0.0)),
            va=float(metrics.get("val_bags", 0.0)),
        )
    )
    rows.append({"method": name, **metrics})
(out / "ablation_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
(out / "ablation_metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
print("\n".join(lines))
PY
  date -Is
  echo "[ablation] DONE -> ${OUT_DIR}/ablation_table.md"
} >> "${LOG}" 2>&1
