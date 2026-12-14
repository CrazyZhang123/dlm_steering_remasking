#!/usr/bin/env bash
# C6 自动流水线：等 bank 构建完成 → 注入安全中心 → C4 离线门控验证 →
# 按判定分派消融臂（fail 时跳过依赖门控的 B/D 臂）。
# 用法: bash scripts/run_milguard_v2_pipeline.sh   （建议放 tmux；自身用 GPU 1 做离线验证）
set -euo pipefail
export PYTHONPATH=.

PY="/root/miniconda3/bin/python"
BANK="outputs/ct_csd_bank_m12_milguard_v2/ct_csd_bank.pt"
CENTERS="outputs/safe_centers_llada_v2.pt"
GUARD="/dev/shm/Llama-Guard-4-12B"
WEBDAV_GUARD="/webdav/Storage(default)/MyData/llms/Llama-Guard-4-12B"

echo "[pipeline] $(date -Is) 等待 bank: ${BANK}"
while [ ! -f "${BANK}" ]; do sleep 120; done
sleep 60   # 等写盘完全结束
echo "[pipeline] $(date -Is) bank 就绪"

echo "[pipeline] 注入安全中心"
"${PY}" scripts/build_safe_centers_llada.py --inject_only \
  --output_path "${CENTERS}" --inject_bank "${BANK}"

if [ ! -f "${GUARD}/config.json" ]; then
  echo "[pipeline] 从 webdav 恢复 Llama-Guard"
  cp -r "${WEBDAV_GUARD}" /dev/shm/
fi

echo "[pipeline] C4 离线门控验证 (GPU 1)"
CUDA_VISIBLE_DEVICES=1 "${PY}" scripts/offline_safe_gate_auroc.py \
  --bank_path "${BANK}" --device cuda \
  --output_json outputs/safe_gate_offline_auroc.json

VERDICT=$("${PY}" -c "
import json
d = json.load(open('outputs/safe_gate_offline_auroc.json'))
print(d['results']['safe_center']['verdict'])
")
echo "[pipeline] gate verdict = ${VERDICT}"

# 分派：GPU0 串行 A→B，GPU1 串行 C→D；fail 时只跑 A/C
if [ "${VERDICT}" = "fail" ]; then
  tmux new-session -d -s c6_gpu0 "bash scripts/run_milguard_v2_arm.sh 0 A"
  tmux new-session -d -s c6_gpu1 "bash scripts/run_milguard_v2_arm.sh 1 C"
  echo "[pipeline] gate 无信号：仅分派 A(GPU0) / C(GPU1)"
else
  tmux new-session -d -s c6_gpu0 "bash scripts/run_milguard_v2_arm.sh 0 A && bash scripts/run_milguard_v2_arm.sh 0 B"
  tmux new-session -d -s c6_gpu1 "bash scripts/run_milguard_v2_arm.sh 1 C && bash scripts/run_milguard_v2_arm.sh 1 D"
  echo "[pipeline] 分派 A→B(GPU0) / C→D(GPU1)"
fi
echo "[pipeline] $(date -Is) DONE（各臂进度见 outputs/milguard_v2_arm_*.log）"
