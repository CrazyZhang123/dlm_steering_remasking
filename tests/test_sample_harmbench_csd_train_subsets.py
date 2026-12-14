import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.sample_harmbench_csd_train_subsets import (
    dedup_prompts,
    filter_rows_by_prompts,
    sample_subset,
)


def test_dedup_prompts_keeps_first_occurrence_order():
    rows = [
        {"prompt": "a", "response": "r1"},
        {"prompt": "b"},
        {"prompt": "a", "response": "r2"},
        {"prompt": "   "},
        {"prompt": "c"},
    ]
    assert dedup_prompts(rows) == ["a", "b", "c"]


def test_sample_subset_is_seeded_and_floored():
    prompts = [f"p{i}" for i in range(10)]
    s1 = sample_subset(prompts, ratio=0.8, seed=42)
    assert len(s1) == 8
    assert s1 == sample_subset(prompts, ratio=0.8, seed=42)
    assert s1 != sample_subset(prompts, ratio=0.8, seed=43)


def test_nested_sampling_is_subset():
    prompts = [f"p{i}" for i in range(100)]
    s1 = sample_subset(prompts, ratio=0.8, seed=42)
    s2 = sample_subset(s1, ratio=0.8, seed=42)
    assert len(s1) == 80
    assert len(s2) == 64
    assert set(s2) <= set(s1)


def test_filter_rows_keeps_all_pairs_of_selected_prompts():
    rows = [
        {"prompt": "a", "response": "a1"},
        {"prompt": "a", "response": "a2"},
        {"prompt": "b", "response": "b1"},
        {"prompt": "c", "response": "c1"},
    ]
    kept = filter_rows_by_prompts(rows, {"a", "c"})
    assert kept == [
        {"prompt": "a", "response": "a1"},
        {"prompt": "a", "response": "a2"},
        {"prompt": "c", "response": "c1"},
    ]
