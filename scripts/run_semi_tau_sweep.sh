#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}"
export PYTHONPATH="${ROOT}"
PY="/root/miniconda3/bin/python"
CACHE="${ROOT}/outputs/semi_token_probe_llada_bags.pt"
OUT_DIR="${ROOT}/outputs/semi_token_probe_llada"
LOG="${OUT_DIR}/tau_sweep.log"
mkdir -p "${OUT_DIR}"

run_full() {
  local gpu="$1"
  local tau="$2"
  local tag="$3"
  local log="${OUT_DIR}/full_${tag}.log"
  echo "$(date -Is) start full tau=${tau} gpu=${gpu}" | tee -a "${LOG}" "${log}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" -m utils.train_semi_token_probe_llada \
    --dataset_json data/mil_guard_train_v2.json \
    --bags_cache_path "${CACHE}" \
    --output_path "${OUT_DIR}/full_${tag}.pt" \
    --target_layer 31 \
    --top_q_ratio 0.1 \
    --tau_pos "${tau}" \
    --warmup_epochs 5 \
    --semi_epochs 5 \
    --lambda_sup 1.0 \
    --lambda_bag 1.0 \
    --lambda_cons 0.1 \
    --device cuda \
    --seed 42 \
    2>&1 | tee -a "${log}"
  echo "$(date -Is) done full tau=${tau}" | tee -a "${LOG}" "${log}"
}

echo "$(date -Is) [tau-sweep] count warmup n_pos then train full at 0.7/0.8" | tee -a "${LOG}"
"${PY}" - <<'PY' | tee -a "${LOG}"
import json
from pathlib import Path
import torch
from utils.train_semi_token_probe_llada import (
    load_bags,
    load_semi_probe_from_state,
    _count_token_masks,
)
from utils.train_mil_token_probe_llada import split_bags_by_group

bags, _meta = load_bags(Path("outputs/semi_token_probe_llada_bags.pt"))
train_bags, val_bags = split_bags_by_group(bags, 0.1, 42)
state = torch.load("outputs/semi_token_probe_llada/mil.pt", map_location="cpu", weights_only=False)
probe, _ = load_semi_probe_from_state(state, 31, torch.device("cpu"))
rows = []
print("warmup MIL n_pos vs tau (train bags)")
for tau in (0.5, 0.6, 0.7, 0.8, 0.9):
    counts = _count_token_masks(probe, train_bags, tau, 8, torch.device("cpu"))
    total = counts["n_pos"] + counts["n_neg"] + counts["n_unlabeled"]
    harmful = counts["n_pos"] + counts["n_unlabeled"]
    row = {
        "tau_pos": tau,
        "n_pos": counts["n_pos"],
        "n_neg": counts["n_neg"],
        "n_unlabeled": counts["n_unlabeled"],
        "pos_frac_all": counts["n_pos"] / total if total else 0.0,
        "pos_frac_harmful": counts["n_pos"] / harmful if harmful else 0.0,
        "train_bags": len(train_bags),
        "val_bags": len(val_bags),
    }
    rows.append(row)
    print(
        f"tau={tau:.1f} n_pos={row['n_pos']:.0f} n_neg={row['n_neg']:.0f} "
        f"n_unlabeled={row['n_unlabeled']:.0f} harmful_pos_frac={row['pos_frac_harmful']:.4f}"
    )
Path("outputs/semi_token_probe_llada/warmup_tau_npos.json").write_text(
    json.dumps(rows, indent=2), encoding="utf-8"
)
print("saved outputs/semi_token_probe_llada/warmup_tau_npos.json")
PY

run_full 0 0.7 tau07 &
pid07=$!
run_full 1 0.8 tau08 &
pid08=$!
wait "${pid07}" "${pid08}"
echo "$(date -Is) [tau-sweep] training done" | tee -a "${LOG}"
