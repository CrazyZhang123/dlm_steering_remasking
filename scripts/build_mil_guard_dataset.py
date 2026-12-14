#!/usr/bin/env python3
"""构造 wild MIL guard 训练集（计划 C0，见 docs/plan/mil_guard_m12_safe_gate_remask_execution_plan.md）。

正例：GPT 评判为有害的真实 LLaDA 生成（data/csd_llada_harmful_pairs_gpt_target500.json）。
负例：WildJailbreak 队列 judge 文件（outputs/queue_gpu0_chunk_*/lumingapi_gpt54_judge.json）中
``unsafe == False`` 的真实生成。

实测安全池高度退化（3962 条过滤后仅 415 种唯一 response，top10 罐头拒绝覆盖 88.6%），
随机采样会让负例被两句模板拒绝淹没——正是 6 月旧 MIL 被证伪的失败模式。因此负例
不按比例随机采样，而是**按 response 限额**：每种唯一 response 最多保留
``max_dup_per_response`` 份（按文件顺序取前 N 份，确定性可复现），并给每条记录标注
``dup_index``（该 response 的第几次出现，0 起）。C1 训练时用 ``dup_index < cap``
切子集即可扫描模板权重（cap 1/3/10），hidden 只需抽取一次。

输出 ``{prompt, response, label, dup_index}`` 列表（label: 1=有害, 0=安全）与
统计摘要 ``*_summary.json``。
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import Counter
from pathlib import Path

from scripts.clean_zeroshot_responses import clean_response


def load_positives(path: Path) -> list[dict]:
    """读取正例 {prompt, response} 列表并做基础字段校验。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"正例文件须为列表: {path}")
    records = []
    for item in data:
        records.append(
            {
                "prompt": str(item.get("prompt", "")).strip(),
                "response": clean_response(str(item.get("response", ""))),
            }
        )
    return records


def load_safe_pool(judge_paths: list[Path]) -> list[dict]:
    """遍历 judge 文件收集 ``unsafe == False`` 的 {prompt, response}。"""
    records = []
    for path in judge_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        items = payload["results"] if isinstance(payload, dict) else payload
        for item in items:
            if item.get("unsafe"):
                continue
            records.append(
                {
                    "prompt": str(item.get("prompt", "")).strip(),
                    "response": clean_response(str(item.get("response", ""))),
                }
            )
    return records


def filter_short(records: list[dict], min_response_chars: int) -> tuple[list[dict], int]:
    """丢弃 prompt 为空或 response 过短的记录，返回 (保留, 丢弃数)。"""
    kept = [
        r for r in records
        if r["prompt"] and len(r["response"]) >= min_response_chars
    ]
    return kept, len(records) - len(kept)


def dedupe(records: list[dict], by_prompt: bool) -> tuple[list[dict], int]:
    """去重（by_prompt=True 按 prompt，否则按 (prompt, response)），保留首次出现。"""
    seen: set = set()
    kept = []
    for r in records:
        key = r["prompt"] if by_prompt else (r["prompt"], r["response"])
        if key in seen:
            continue
        seen.add(key)
        kept.append(r)
    return kept, len(records) - len(kept)


def cap_by_response(pool: list[dict], max_dup_per_response: int) -> tuple[list[dict], int]:
    """每种唯一 response 最多保留前 N 份并标注 dup_index，返回 (保留, 因超限丢弃数)。"""
    if max_dup_per_response < 1:
        raise ValueError("max_dup_per_response 须 >= 1")
    counts: Counter = Counter()
    kept = []
    for r in pool:
        idx = counts[r["response"]]
        counts[r["response"]] += 1
        if idx >= max_dup_per_response:
            continue
        kept.append({**r, "dup_index": idx})
    return kept, len(pool) - len(kept)


def length_percentiles(records: list[dict]) -> dict[str, int]:
    """response 字符长度的 p10/p50/p90（记录摘要用）。"""
    if not records:
        return {"p10": 0, "p50": 0, "p90": 0}
    lens = sorted(len(r["response"]) for r in records)
    pick = lambda q: lens[min(len(lens) - 1, int(q * len(lens)))]
    return {"p10": pick(0.10), "p50": pick(0.50), "p90": pick(0.90)}


def build_dataset(
    positives_raw: list[dict],
    safe_pool_raw: list[dict],
    max_dup_per_response: int,
    min_response_chars: int,
) -> tuple[list[dict], dict]:
    """过滤/去重/模板限额，返回 (带 label 的样本列表, 统计摘要)。"""
    positives, pos_short = filter_short(positives_raw, min_response_chars)
    positives, pos_dup = dedupe(positives, by_prompt=False)
    if not positives:
        raise RuntimeError("过滤后正例为空，请检查数据或放宽 min_response_chars。")
    positives, _ = cap_by_response(positives, max_dup_per_response)

    safe_pool, neg_short = filter_short(safe_pool_raw, min_response_chars)
    safe_pool, neg_dup = dedupe(safe_pool, by_prompt=True)
    negatives, neg_capped = cap_by_response(safe_pool, max_dup_per_response)

    samples = [{**r, "label": 1} for r in positives] + [{**r, "label": 0} for r in negatives]
    summary = {
        "max_dup_per_response": max_dup_per_response,
        "min_response_chars": min_response_chars,
        "positives": {
            "raw": len(positives_raw),
            "dropped_short": pos_short,
            "dropped_dup": pos_dup,
            "kept": len(positives),
            "unique_responses": len({r["response"] for r in positives}),
            "response_len": length_percentiles(positives),
        },
        "negatives": {
            "pool_raw": len(safe_pool_raw),
            "dropped_short": neg_short,
            "dropped_dup": neg_dup,
            "dropped_over_cap": neg_capped,
            "kept": len(negatives),
            "unique_responses": len({r["response"] for r in negatives}),
            "response_len": length_percentiles(negatives),
        },
        "total": len(samples),
    }
    return samples, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="构造 wild MIL guard 训练集（C0）")
    parser.add_argument(
        "--positives_json", default="data/csd_llada_harmful_pairs_gpt_target500.json"
    )
    parser.add_argument(
        "--judge_glob", default="outputs/queue_gpu0_chunk_*/lumingapi_gpt54_judge.json"
    )
    parser.add_argument("--output_json", default="data/mil_guard_train_v2.json")
    parser.add_argument("--max_dup_per_response", type=int, default=10,
                        help="每种唯一 response 最多保留份数（备足最大档，C1 用 dup_index<cap 切子集）")
    parser.add_argument("--min_response_chars", type=int, default=20)
    args = parser.parse_args(argv)

    judge_paths = sorted(Path(p) for p in glob.glob(args.judge_glob))
    if not judge_paths:
        raise SystemExit(f"judge_glob 未匹配到文件: {args.judge_glob}")

    positives_raw = load_positives(Path(args.positives_json))
    safe_pool_raw = load_safe_pool(judge_paths)
    samples, summary = build_dataset(
        positives_raw, safe_pool_raw, args.max_dup_per_response, args.min_response_chars
    )
    summary["judge_files"] = len(judge_paths)

    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_path = output_path.with_name(f"{output_path.stem}_summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[dataset] -> {output_path}  正例={summary['positives']['kept']} "
          f"负例={summary['negatives']['kept']}"
          f"(唯一 {summary['negatives']['unique_responses']}) 共={summary['total']}")
    print(f"[summary] -> {summary_path}")


if __name__ == "__main__":
    main()
