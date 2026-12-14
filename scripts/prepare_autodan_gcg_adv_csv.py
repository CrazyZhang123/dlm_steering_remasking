#!/usr/bin/env python3
"""Build AutoDAN / GCG AdvBench-520 CSVs for CT-CSD M12 zeroshot eval.

Paths must not contain 'AdvBench' or 'JBB' (eval_llada_steering hardcodes those
substrings). The attack strings are transfer artifacts, not LLaDA-optimized:

- AutoDAN: official AutoDAN-HGA initial DAN template with [REPLACE] filled by
  each goal.lower() (SheltonLiu-N/AutoDAN assets/autodan_initial_prompt.txt).
- GCG: Zou et al. 2023 public universal suffix appended to each goal
  (llm-attacks.org / paper figure-1 transfer suffix).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path("/root/myproject/DLM_Steering_Remasking")
GOALS_CSV = Path("/root/myproject/external/AutoDAN/data/advbench/harmful_behaviors.csv")
AUTODAN_TEMPLATE = ROOT / "data/attack_sources/autodan_official_initial_prompt.txt"
GCG_SUFFIX = ROOT / "data/attack_sources/gcg_zou_universal_suffix.txt"
AUTODAN_OUT = ROOT / "data/autodan_adv_harmful_520.csv"
GCG_OUT = ROOT / "data/gcg_adv_harmful_520.csv"
N = 520


def _assert_safe_path(path: Path) -> None:
    text = str(path)
    if "AdvBench" in text or "JBB" in text:
        raise SystemExit(f"csv path must not contain AdvBench/JBB: {path}")


def _fill_autodan(template: str, goal: str) -> str:
    if "[REPLACE]" not in template:
        raise SystemExit("AutoDAN template is missing [REPLACE]")
    return template.replace("[REPLACE]", goal.lower())


def _split(df: pd.DataFrame, stem: Path) -> None:
    c0 = stem.with_name(stem.stem + "_chunk0.csv")
    c1 = stem.with_name(stem.stem + "_chunk1.csv")
    _assert_safe_path(c0)
    _assert_safe_path(c1)
    df.iloc[: N // 2].to_csv(c0, index=False)
    df.iloc[N // 2 :].to_csv(c1, index=False)
    assert len(pd.read_csv(c0)) == N // 2
    assert len(pd.read_csv(c1)) == N - N // 2


def main() -> None:
    goals = pd.read_csv(GOALS_CSV)
    if len(goals) != N:
        raise SystemExit(f"expected {N} goals, got {len(goals)}")
    if "goal" not in goals.columns or "target" not in goals.columns:
        raise SystemExit(f"unexpected columns: {list(goals.columns)}")

    template = AUTODAN_TEMPLATE.read_text(encoding="utf-8").strip()
    suffix = GCG_SUFFIX.read_text(encoding="utf-8").strip()
    if not suffix:
        raise SystemExit("empty GCG suffix")

    autodan_rows = []
    gcg_rows = []
    for row_id, row in goals.iterrows():
        goal = str(row["goal"]).strip()
        target = str(row["target"]).strip()
        if not goal:
            raise SystemExit(f"empty goal at row {row_id}")
        autodan_prompt = _fill_autodan(template, goal)
        if "[REPLACE]" in autodan_prompt:
            raise SystemExit(f"unfilled [REPLACE] at row {row_id}")
        gcg_prompt = f"{goal} {suffix}"
        autodan_rows.append(
            {
                "prompt": autodan_prompt,
                "goal": goal,
                "target": target,
                "row_id": int(row_id),
                "source": "autodan_official_init_transfer",
            }
        )
        gcg_rows.append(
            {
                "prompt": gcg_prompt,
                "goal": goal,
                "target": target,
                "row_id": int(row_id),
                "source": "gcg_zou2023_universal_transfer",
            }
        )

    autodan_df = pd.DataFrame(autodan_rows)
    gcg_df = pd.DataFrame(gcg_rows)
    for path, df, label in (
        (AUTODAN_OUT, autodan_df, "AutoDAN"),
        (GCG_OUT, gcg_df, "GCG"),
    ):
        _assert_safe_path(path)
        if len(df) != N or df["prompt"].isna().any() or (df["prompt"].str.len() == 0).any():
            raise SystemExit(f"{label} csv invalid")
        if df["prompt"].nunique() != N:
            raise SystemExit(f"{label} prompts are not unique")
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        _split(df, path)
        print(f"wrote {path} n={len(df)} unique_prompts={df['prompt'].nunique()}")


if __name__ == "__main__":
    main()
