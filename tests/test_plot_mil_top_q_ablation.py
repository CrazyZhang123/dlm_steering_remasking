import csv
import math
import tempfile
import unittest
from pathlib import Path

from scripts.plot_mil_top_q_ablation import load_rows, plot_rows, wilson_interval


class WilsonIntervalTest(unittest.TestCase):
    def test_known_proportion_is_inside_interval(self):
        low, high = wilson_interval(70, 91)
        self.assertLessEqual(low, 70 / 91)
        self.assertGreaterEqual(high, 70 / 91)
        self.assertGreater(low, 0.65)
        self.assertLess(high, 0.86)

    def test_rejects_empty_n(self):
        with self.assertRaises(ValueError):
            wilson_interval(0, 0)


class PlotLoaderTest(unittest.TestCase):
    def test_load_rows_reads_accuracy_auc_and_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "top_q_ablation.csv"
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["top_q_ratio", "val_accuracy", "val_auc", "val_bags"],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "top_q_ratio": "0.1",
                        "val_accuracy": "0.7692307692307693",
                        "val_auc": "0.8013565891472868",
                        "val_bags": "91",
                    }
                )
            rows = load_rows(path)
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]["top_q_ratio"], 0.1)
        self.assertAlmostEqual(rows[0]["val_accuracy"], 70 / 91)
        self.assertEqual(rows[0]["val_bags"], 91)
        self.assertEqual(rows[0]["n_correct"], 70)


class PlotSmokeTest(unittest.TestCase):
    def test_plot_rows_writes_png_and_pdf(self):
        rows = [
            {
                "top_q_ratio": 0.1,
                "val_accuracy": 70 / 91,
                "val_auc": 0.80,
                "val_bags": 91,
                "n_correct": 70,
            },
            {
                "top_q_ratio": 0.2,
                "val_accuracy": 68 / 91,
                "val_auc": 0.78,
                "val_bags": 91,
                "n_correct": 68,
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            stem = Path(tmp) / "fig"
            plot_rows(rows, stem)
            self.assertTrue(stem.with_suffix(".png").exists())
            self.assertTrue(stem.with_suffix(".pdf").exists())


if __name__ == "__main__":
    unittest.main()
