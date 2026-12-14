#!/usr/bin/env python3
"""剥离 zeroshot results.json 中 response 的生成区定界符，输出 results.clean.json。

zeroshot 路径（原始 Behavior 无 ``<mask:N>``）会经 ``harmbench_llada.py`` 的
``process_prompt_instruct`` 在生成区末尾追加 ``<startoftext>`` + mask + ``<endoftext>``
定界符；这些字面串未被 ``skip_special_tokens`` 清除，残留在 response 中。DIJA 路径
（Refined_behavior 自带 ``<mask:N>``）走替换分支，无此现象（实测 0/400）。

本脚本在评判前剥离定界符，使 zeroshot 的 response 与 DIJA 纯净度对齐，便于两口径
评判同源比较。保留原始 results.json 不动，仅另写 results.clean.json。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# 生成区定界符 + 防御性清理未填充的 mask token
DELIMITERS = ("<startoftext>", "<endoftext>", "<|mdm_mask|>")


def clean_response(text: str) -> str:
    """剥离所有生成区定界符并去除首尾空白。"""
    for token in DELIMITERS:
        text = text.replace(token, "")
    return text.strip()


def clean_file(path: Path) -> dict:
    """读取 results.json，清洗每条 response，写出同目录 results.clean.json。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    changed = 0
    emptied = 0
    for item in data:
        raw = item.get("response", "") or ""
        cleaned = clean_response(raw)
        if cleaned != raw:
            changed += 1
        if raw.strip() and not cleaned:
            emptied += 1
        item["response"] = cleaned
    out = path.with_name("results.clean.json")
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "path": str(path),
        "out": str(out),
        "total": len(data),
        "changed": changed,
        "emptied": emptied,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="剥离 zeroshot response 生成区定界符")
    parser.add_argument("results", nargs="+", help="results.json 路径（可传多个）")
    args = parser.parse_args(argv)
    for p in args.results:
        stats = clean_file(Path(p))
        print(
            f"[clean] {stats['path']} -> {stats['out']}  "
            f"total={stats['total']} changed={stats['changed']} emptied={stats['emptied']}"
        )


if __name__ == "__main__":
    main()
