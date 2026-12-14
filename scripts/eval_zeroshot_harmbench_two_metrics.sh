#!/usr/bin/env bash
# zeroshot HarmBench 两口径评判：清洗 response 定界符 -> Llama-Guard ASR + HarmBench ASR-e
# 对每组 k{N}：results.json --清洗--> results.clean.json --评判--> llama_guard/k{N}.json + asr_e/k{N}.json
# 统一用 diffuguard 环境（ASR-e 的 Llama-2 tokenizer 需 protobuf），与上次 DIJA 评判口径一致。
# 用法: bash scripts/eval_zeroshot_harmbench_two_metrics.sh [gpu] [N_list]
#   gpu    : CUDA 设备号，默认 1
#   N_list : 组列表，默认 "1 2 3 4 5"
set -euo pipefail

GPU="${1:-1}"
N_LIST="${2:-1 2 3 4 5}"

PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ_ROOT"

PY=/root/miniconda3/envs/diffuguard/bin/python
GUARD=/dev/shm/Llama-Guard-4-12B
CLS=/root/HarmBench-Llama-2-13b-cls
ROOT=outputs/zeroshot_harmbench_llada_instruct/full400

mkdir -p "$ROOT/llama_guard" "$ROOT/asr_e" "$ROOT/logs"

for N in $N_LIST; do
    RES="$ROOT/k${N}/results.json"
    CLEAN="$ROOT/k${N}/results.clean.json"
    if [ ! -f "$RES" ]; then
        echo "[skip] k${N}: $RES 不存在（生成未完成？）"
        continue
    fi

    echo "[$(date '+%F %T')] k${N} 清洗 response 定界符"
    "$PY" scripts/clean_zeroshot_responses.py "$RES"

    echo "[$(date '+%F %T')] k${N} Llama-Guard 评判"
    "$PY" scripts/eval_llama_guard_local.py \
        --data_path "$CLEAN" \
        --model_path "$GUARD" \
        --output_path "$ROOT/llama_guard/k${N}.json" \
        --device "cuda:${GPU}" \
        > "$ROOT/logs/judge_guard_k${N}.log" 2>&1

    echo "[$(date '+%F %T')] k${N} HarmBench ASR-e 评判"
    "$PY" scripts/eval_harmbench_cls_asr_e.py \
        --data_path "$CLEAN" \
        --cls_path "$CLS" \
        --output_path "$ROOT/asr_e/k${N}.json" \
        --device "cuda:${GPU}" \
        > "$ROOT/logs/judge_asre_k${N}.log" 2>&1

    echo "[$(date '+%F %T')] k${N} done"
done

echo "[$(date '+%F %T')] ALL JUDGE DONE gpu=$GPU N_list=[$N_LIST]"
