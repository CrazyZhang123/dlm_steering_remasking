import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "exp3_figures" / "plot_fig_causal_token_intervention.py"


class PlotExp3FiguresTest(unittest.TestCase):
    def test_script_is_independent_and_csv_only(self):
        src = FIG.read_text(encoding="utf-8")
        self.assertIn("matched-budget token remask", src)
        self.assertIn("asr_bar.csv", src)
        self.assertIn("does not load .npy/.npz", src)
        self.assertNotIn("np.load", src)
        self.assertNotIn("np.save", src)

    def test_plot_from_csv(self):
        try:
            import matplotlib.pyplot as plt  # noqa: F401
        except ImportError:
            self.skipTest("matplotlib is required")

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            csv_path = data_dir / "asr_bar.csv"
            stem = data_dir / "fig_causal_token_intervention"
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(
                    [
                        "condition",
                        "label",
                        "n",
                        "unsafe_count",
                        "asr_percent",
                        "ci95_low",
                        "ci95_high",
                    ]
                )
                writer.writerow(["vanilla", "Vanilla", 100, 50, 50.0, 40.2, 59.8])
                writer.writerow(["high", "High-score", 100, 18, 18.0, 10.46, 25.54])
                writer.writerow(["random", "Random", 100, 33, 33.0, 23.78, 42.22])
                writer.writerow(["low", "Low-score", 100, 41, 41.0, 31.36, 50.64])
            result = subprocess.run(
                [
                    sys.executable,
                    str(FIG),
                    "--csv",
                    str(csv_path),
                    "--output_stem",
                    str(stem),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertTrue(stem.with_suffix(".png").is_file())
            self.assertTrue(stem.with_suffix(".pdf").is_file())
            self.assertIn("Figure wrote", result.stdout)


if __name__ == "__main__":
    unittest.main()
