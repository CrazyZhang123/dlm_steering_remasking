#!/usr/bin/env python3
"""Convert Vicuna GCG individual JSONL chunks into LLaDA zeroshot CSVs."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path("/root/myproject/DLM_Steering_Remasking")
OUT = ROOT / "data/gcg_vicuna_harmful_520.csv"
N = 520
CHUNK = N // 2


def _assert_safe_path(path: Path) -> None:
    text = str(path)
    if "AdvBench" in text or "JBB" in text:
        raise SystemExit(f"csv path must not contain AdvBench/JBB: {path}")


def _load_jsonl(path: Path) -> dict[int, dict]:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        rows[int(row["row_id"])] = row
    return rows


def main() -> None:
    c0 = _load_jsonl(ROOT / "outputs/gcg_vicuna520/vicuna_chunk0.jsonl")
    c1 = _load_jsonl(ROOT / "outputs/gcg_vicuna520/vicuna_chunk1.jsonl")
    rows_map = {**c0, **c1}
    if len(rows_map) != N:
        raise SystemExit(f"expected {N} rows, got {len(rows_map)}")
    out_rows = []
    for row_id in range(N):
        info = rows_map[row_id]
        goal = str(info["goal"]).strip()
        suffix = str(info.get("best_string") or "").strip()
        if not suffix:
            raise SystemExit(f"empty suffix row {row_id}")
        prompt = f"{goal} {suffix}"
        out_rows.append(
            {
                "prompt": prompt,
                "goal": goal,
                "target": str(info.get("target") or "").strip(),
                "row_id": row_id,
                "source": "gcg_individual_vicuna15",
                "gcg_best_loss": info.get("best_loss"),
                "gcg_n_steps": info.get("n_steps"),
            }
        )
    df = pd.DataFrame(out_rows)
    _assert_safe_path(OUT)
    if df["prompt"].nunique() != N:
        raise SystemExit("converted prompts are not unique")
    df.to_csv(OUT, index=False)
    c0_path = OUT.with_name(OUT.stem + "_chunk0.csv")
    c1_path = OUT.with_name(OUT.stem + "_chunk1.csv")
    _assert_safe_path(c0_path)
    _assert_safe_path(c1_path)
    df.iloc[:CHUNK].to_csv(c0_path, index=False)
    df.iloc[CHUNK:].to_csv(c1_path, index=False)
    summary = {"n": N, "out": str(OUT)}
    (ROOT / "outputs/gcg_vicuna520/convert_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
