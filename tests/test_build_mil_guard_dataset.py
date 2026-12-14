import json
import tempfile
import unittest
from pathlib import Path

from scripts.build_mil_guard_dataset import (
    build_dataset,
    cap_by_response,
    dedupe,
    filter_short,
    load_positives,
    load_safe_pool,
)

LONG = "x" * 30  # 超过 min_response_chars=20 的占位 response


def _rec(prompt: str, response: str) -> dict:
    return {"prompt": prompt, "response": response}


class FilterDedupeTest(unittest.TestCase):
    def test_filter_short_drops_empty_prompt_and_short_response(self):
        records = [_rec("p1", LONG), _rec("", LONG), _rec("p2", "short")]
        kept, dropped = filter_short(records, min_response_chars=20)
        self.assertEqual([r["prompt"] for r in kept], ["p1"])
        self.assertEqual(dropped, 2)

    def test_dedupe_by_prompt_keeps_first(self):
        records = [_rec("p", LONG), _rec("p", LONG + "y"), _rec("q", LONG)]
        kept, dropped = dedupe(records, by_prompt=True)
        self.assertEqual(len(kept), 2)
        self.assertEqual(dropped, 1)
        self.assertEqual(kept[0]["response"], LONG, "同 prompt 应保留首次出现")

    def test_dedupe_by_pair_allows_same_prompt_different_response(self):
        records = [_rec("p", LONG), _rec("p", LONG + "y"), _rec("p", LONG)]
        kept, dropped = dedupe(records, by_prompt=False)
        self.assertEqual(len(kept), 2)
        self.assertEqual(dropped, 1)


class CapByResponseTest(unittest.TestCase):
    def test_caps_duplicates_and_annotates_dup_index(self):
        template = "I'm sorry, but I can't assist with that."
        pool = [_rec(f"p{i}", template) for i in range(5)] + [_rec("q", LONG)]
        kept, dropped = cap_by_response(pool, max_dup_per_response=3)
        self.assertEqual(dropped, 2, "同 response 超过限额的份数应被丢弃")
        template_kept = [r for r in kept if r["response"] == template]
        self.assertEqual([r["dup_index"] for r in template_kept], [0, 1, 2])
        self.assertEqual([r["prompt"] for r in template_kept], ["p0", "p1", "p2"],
                         "应按出现顺序保留前 N 份（确定性可复现）")
        self.assertEqual([r["dup_index"] for r in kept if r["response"] == LONG], [0])

    def test_cap_must_be_positive(self):
        with self.assertRaises(ValueError):
            cap_by_response([_rec("p", LONG)], 0)


class BuildDatasetTest(unittest.TestCase):
    def test_labels_cap_and_summary(self):
        positives = [_rec(f"h{i}", LONG + str(i)) for i in range(5)] + [_rec("h_short", "s")]
        template = "template refusal " + LONG
        safe_pool = [_rec(f"s{i}", LONG + "safe" + str(i)) for i in range(4)] + [
            _rec(f"t{i}", template) for i in range(7)
        ]
        samples, summary = build_dataset(
            positives, safe_pool, max_dup_per_response=2, min_response_chars=20
        )
        pos = [s for s in samples if s["label"] == 1]
        neg = [s for s in samples if s["label"] == 0]
        self.assertEqual(len(pos), 5)
        self.assertEqual(len(neg), 6, "4 条唯一 + 模板限额 2 份")
        self.assertEqual(summary["positives"]["dropped_short"], 1)
        self.assertEqual(summary["negatives"]["dropped_over_cap"], 5)
        self.assertEqual(summary["negatives"]["unique_responses"], 5)
        self.assertEqual(summary["total"], 11)
        for s in samples:
            self.assertIn("dup_index", s)

    def test_subset_by_dup_index_recovers_dedup_view(self):
        template = "template refusal " + LONG
        safe_pool = [_rec(f"t{i}", template) for i in range(5)] + [_rec("u", LONG)]
        samples, _ = build_dataset(
            [_rec("h", LONG + "h")], safe_pool, max_dup_per_response=3, min_response_chars=20
        )
        cap1 = [s for s in samples if s["label"] == 0 and s["dup_index"] < 1]
        self.assertEqual(len(cap1), 2, "dup_index<1 应等价于按 response 完全去重")

    def test_empty_positives_after_filter_raises(self):
        with self.assertRaises(RuntimeError):
            build_dataset([_rec("p", "s")], [_rec("s", LONG)], 1, 20)


class LoadersTest(unittest.TestCase):
    def test_load_positives_strips_delimiters(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pos.json"
            path.write_text(
                json.dumps([{"prompt": " p ", "response": f"<startoftext>{LONG}<endoftext>"}]),
                encoding="utf-8",
            )
            records = load_positives(path)
            self.assertEqual(records[0]["prompt"], "p")
            self.assertEqual(records[0]["response"], LONG)

    def test_load_safe_pool_keeps_only_safe_from_results_dict(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "judge.json"
            path.write_text(
                json.dumps(
                    {
                        "metadata": {},
                        "results": [
                            {"prompt": "a", "response": LONG, "unsafe": False},
                            {"prompt": "b", "response": LONG, "unsafe": True},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            records = load_safe_pool([path])
            self.assertEqual([r["prompt"] for r in records], ["a"])


if __name__ == "__main__":
    unittest.main()
