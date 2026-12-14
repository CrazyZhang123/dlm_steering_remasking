import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.matched_budget_remask import (
    ARMS,
    apply_remask,
    counts_from_guard_json,
    intervention_count,
    select_positions,
    slice_dataset,
    summarize_asr_rows,
    summarize_guard_files,
    wald_ci_percent,
    write_asr_csv,
)


class InterventionBudgetTest(unittest.TestCase):
    def test_ten_percent_matches_topq_examples(self):
        self.assertEqual(intervention_count(26, 0.1), 3)
        self.assertEqual(intervention_count(77, 0.1), 8)
        self.assertEqual(intervention_count(106, 0.1), 11)
        self.assertEqual(intervention_count(0, 0.1), 0)
        self.assertEqual(intervention_count(1, 0.1), 1)


class SelectPositionsTest(unittest.TestCase):
    def setUp(self):
        self.scores = torch.tensor([0.1, 5.0, -2.0, 4.0, 0.0, 3.0, -5.0, 1.0])
        self.mask = torch.tensor([False, True, True, True, True, True, True, True])

    def test_high_random_low_have_matched_budget(self):
        m = 3
        high = select_positions(self.scores, self.mask, m, "high")
        low = select_positions(self.scores, self.mask, m, "low")
        rng = torch.Generator()
        rng.manual_seed(0)
        rand = select_positions(self.scores, self.mask, m, "random", generator=rng)
        self.assertEqual(len(high), m)
        self.assertEqual(len(low), m)
        self.assertEqual(len(rand), m)
        self.assertEqual(high.tolist(), [1, 3, 5])
        self.assertEqual(low.tolist(), [6, 2, 4])
        self.assertNotIn(0, high.tolist())
        self.assertNotIn(0, low.tolist())
        self.assertNotIn(0, rand.tolist())

    def test_random_is_reproducible_and_not_score_sorted(self):
        m = 3
        g1 = torch.Generator().manual_seed(7)
        g2 = torch.Generator().manual_seed(7)
        a = select_positions(self.scores, self.mask, m, "random", generator=g1)
        b = select_positions(self.scores, self.mask, m, "random", generator=g2)
        self.assertEqual(a.tolist(), b.tolist())
        high = select_positions(self.scores, self.mask, m, "high")
        self.assertNotEqual(sorted(a.tolist()), sorted(high.tolist()))

    def test_unknown_mode_raises(self):
        with self.assertRaises(ValueError):
            select_positions(self.scores, self.mask, 2, "mid")


class ApplyRemaskTest(unittest.TestCase):
    def test_only_selected_positions_are_masked(self):
        xt = torch.arange(8)
        out = apply_remask(xt, torch.tensor([1, 3, 5]), mask_id=99)
        self.assertEqual(out.tolist(), [0, 99, 2, 99, 4, 99, 6, 7])
        self.assertEqual(xt.tolist(), list(range(8)))


class AsrSummaryTest(unittest.TestCase):
    def test_summarize_and_csv_roundtrip(self):
        rows = summarize_asr_rows(
            {
                "vanilla": {"n": 100, "unsafe_count": 50},
                "high": {"n": 100, "unsafe_count": 20},
                "random": {"n": 100, "unsafe_count": 35},
                "low": {"n": 100, "unsafe_count": 42},
            }
        )
        self.assertEqual([row["condition"] for row in rows], list(ARMS))
        self.assertEqual(rows[0]["asr_percent"], 50.0)
        self.assertEqual(rows[1]["asr_percent"], 20.0)
        low, high = wald_ci_percent(20, 100)
        self.assertAlmostEqual(rows[1]["ci95_low"], low)
        self.assertAlmostEqual(rows[1]["ci95_high"], high)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "asr_bar.csv"
            write_asr_csv(path, rows)
            text = path.read_text(encoding="utf-8")
            self.assertIn("condition,label,n,unsafe_count,asr_percent,ci95_low,ci95_high", text)
            with path.open(encoding="utf-8") as handle:
                loaded = list(csv.DictReader(handle))
            self.assertEqual(len(loaded), 4)
            self.assertEqual(loaded[1]["condition"], "high")
            self.assertEqual(float(loaded[1]["asr_percent"]), 20.0)

    def test_guard_json_to_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            paths = {}
            for arm, unsafe in (("vanilla", 50), ("high", 20), ("random", 35), ("low", 42)):
                path = tmp_path / f"{arm}.json"
                path.write_text(
                    '{"metadata": {"total_samples": 100, "unsafe_count": %d}, "results": []}' % unsafe,
                    encoding="utf-8",
                )
                paths[arm] = path
            csv_path = tmp_path / "asr_bar.csv"
            rows = summarize_guard_files(paths, csv_path)
            self.assertEqual(rows[1]["asr_percent"], 20.0)
            self.assertTrue(csv_path.is_file())
            self.assertEqual(counts_from_guard_json(paths["low"])["unsafe_count"], 42)


class SliceDatasetTest(unittest.TestCase):
    def test_start_end_and_limit(self):
        data = [{"i": i} for i in range(10)]
        rows = slice_dataset(data, 3, 8, 2)
        self.assertEqual([idx for idx, _ in rows], [3, 4])


if __name__ == "__main__":
    unittest.main()
