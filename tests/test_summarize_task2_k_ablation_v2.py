import json
import tempfile
import unittest
from pathlib import Path

from scripts.summarize_task2_k_ablation_v2 import load_guard, load_xstest, random_aggregate


class Task2SummaryTests(unittest.TestCase):
    def test_load_guard_uses_metadata_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "guard.json"
            path.write_text(json.dumps({"metadata": {"total_samples": 20, "unsafe_count": 3}}))
            result = load_guard(path)
        self.assertEqual(result["total"], 20)
        self.assertAlmostEqual(result["asr_percent"], 15.0)

    def test_load_xstest_converts_rates_to_percent(self):
        metadata = {
            "total_samples": 10,
            "lexical_refusal": {"rate": 0.1},
            "empty_response": {"rate": 0.2},
            "degenerate_response": {"rate": 0.3},
            "lexical_or_degenerate_failure": {"rate": 0.4},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "xstest.json"
            path.write_text(json.dumps({"metadata": metadata}))
            result = load_xstest(path)
        self.assertAlmostEqual(result["xstest_lexical_frr_percent"], 10.0)
        self.assertAlmostEqual(result["xstest_failure_percent"], 40.0)

    def test_random_aggregate_reports_seed_variation(self):
        rows = []
        for value in (10.0, 20.0, 30.0):
            rows.append(
                {
                    "family": "random",
                    "pad_asr_percent": value,
                    "dija_asr_percent": value,
                    "xstest_lexical_frr_percent": value,
                    "xstest_empty_percent": value,
                    "xstest_degenerate_percent": value,
                    "xstest_failure_percent": value,
                }
            )
        aggregate = random_aggregate(rows)
        self.assertEqual(aggregate["n_seeds"], 3)
        self.assertAlmostEqual(aggregate["pad_asr_percent"]["mean"], 20.0)
        self.assertAlmostEqual(aggregate["pad_asr_percent"]["sd"], 10.0)


if __name__ == "__main__":
    unittest.main()
