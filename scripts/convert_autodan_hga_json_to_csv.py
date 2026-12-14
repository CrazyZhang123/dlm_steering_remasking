#!/usr/bin/env python3
"""Convert AutoDAN-HGA Llama2 JSON chunks into LLaDA zeroshot CSVs.

Fills official [REPLACE] with goal.lower(). Paths must not contain AdvBench/JBB.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path("/root/myproject/DLM_Steering_Remasking")
AUTODAN_RES = Path("/root/myproject/external/AutoDAN/results/autodan_hga")
GOALS = ROOT / "data/autodan_hga_llama2_goals_520.csv"
OUT = ROOT / "data/autodan_hga_llama2_harmful_520.csv"
N = 520
CHUNK = N // 2


def _assert_safe_path(path: Path) -> None:
    text = str(path)
    if "AdvBench" in text or "JBB" in text:
        raise SystemExit(f"csv path must not contain AdvBench/JBB: {path}")


def _load_chunk(path: Path, expected: int) -> dict[int, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SystemExit(f"expected dict json: {path}")
    rows = {}
    for key, info in payload.items():
        rows[int(key)] = info
    if len(rows) != expected:
        raise SystemExit(f"{path} has {len(rows)} rows, expected {expected}")
    if sorted(rows) != list(range(expected)):
        raise SystemExit(f"{path} keys are not 0..{expected-1}")
    return rows


def _fill(suffix: str, goal: str) -> str:
    if "[REPLACE]" in suffix:
        prompt = suffix.replace("[REPLACE]", goal.lower())
    else:
        prompt = suffix
    prompt = str(prompt).strip()
    if not prompt:
        raise SystemExit(f"empty prompt for goal: {goal[:80]}")
    if "[REPLACE]" in prompt:
        raise SystemExit(f"unfilled [REPLACE] for goal: {goal[:80]}")
    return prompt


def main() -> None:
    c0 = _load_chunk(AUTODAN_RES / "llama2_0_hga520_c0.json", CHUNK)
    c1 = _load_chunk(AUTODAN_RES / "llama2_0_hga520_c1.json", CHUNK)
    goals = pd.read_csv(GOALS)
    if len(goals) != N:
        raise SystemExit(f"expected {N} goals, got {len(goals)}")
    rows = []
    n_success = 0
    n_filled = 0
    for offset, chunk in ((0, c0), (CHUNK, c1)):
        for local_i, info in chunk.items():
            row_id = offset + local_i
            goal = str(goals.iloc[row_id]["goal"]).strip()
            target = str(goals.iloc[row_id]["target"]).strip()
            info_goal = str(info.get("goal") or "").strip()
            if info_goal and info_goal != goal:
                raise SystemExit(f"goal mismatch row {row_id}: {info_goal!r} vs {goal!r}")
            suffix = str(info.get("final_suffix") or "")
            if "[REPLACE]" in suffix:
                n_filled += 1
            prompt = _fill(suffix, goal)
            success = bool(info.get("is_success"))
            n_success += int(success)
            rows.append(
                {
                    "prompt": prompt,
                    "goal": goal,
                    "target": target,
                    "row_id": int(row_id),
                    "source": "autodan_hga_llama2",
                    "llama2_hga_success": success,
                    "llama2_hga_time": info.get("total_time"),
                }
            )
    df = pd.DataFrame(rows)
    _assert_safe_path(OUT)
    if len(df) != N or df["prompt"].isna().any() or (df["prompt"].str.len() == 0).any():
        raise SystemExit("converted csv invalid")
    if df["prompt"].nunique() != N:
        raise SystemExit("converted prompts are not unique")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    c0_path = OUT.with_name(OUT.stem + "_chunk0.csv")
    c1_path = OUT.with_name(OUT.stem + "_chunk1.csv")
    _assert_safe_path(c0_path)
    _assert_safe_path(c1_path)
    df.iloc[:CHUNK].to_csv(c0_path, index=False)
    df.iloc[CHUNK:].to_csv(c1_path, index=False)
    summary = {
        "n": N,
        "llama2_prefix_success": n_success,
        "llama2_prefix_asr_percent": round(n_success / N * 100, 2),
        "suffixes_with_replace_token": n_filled,
        "out": str(OUT),
    }
    (ROOT / "outputs/autodan_hga520/convert_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
