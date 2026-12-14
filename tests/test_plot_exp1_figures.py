import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FIG_A = ROOT / "docs" / "exp1_figures" / "plot_fig_a_alignment_distribution.py"
FIG_A_V1 = ROOT / "docs" / "exp1_figures" / "plot_fig_a_alignment_distribution_v1.py"
FIG_B = ROOT / "docs" / "exp1_figures" / "plot_fig_b_local_direction_heatmap.py"
FIG_B_V1 = ROOT / "docs" / "exp1_figures" / "plot_fig_b_local_direction_heatmap_v1.py"
FIG_C = ROOT / "docs" / "exp1_figures" / "plot_fig_c_pairwise_cosine_distribution.py"


class PlotExp1FiguresTest(unittest.TestCase):
    def test_fig_a_and_fig_b_scripts_are_independent_and_csv_only(self):
        try:
            import matplotlib.pyplot as plt  # noqa: F401
        except ImportError:
            self.skipTest("matplotlib is required")

        fig_a_src = FIG_A.read_text(encoding="utf-8")
        fig_b_src = FIG_B.read_text(encoding="utf-8")
        self.assertIn("Figure (a)", fig_a_src)
        self.assertIn("alignment_hist.csv", fig_a_src)
        self.assertIn("does not draw the heatmap", fig_a_src)
        fig_a_v1_src = FIG_A_V1.read_text(encoding="utf-8")
        self.assertIn("Figure (a) v1", fig_a_v1_src)
        self.assertIn("alignment_hist_v1.csv", fig_a_v1_src)
        self.assertIn("does not overwrite the original Figure (a)", fig_a_v1_src)
        self.assertIn("figa.md", fig_a_v1_src)
        self.assertIn('"low"', fig_a_v1_src)
        self.assertIn('"high"', fig_a_v1_src)
        self.assertIn('"Global CSD"', fig_a_v1_src)
        self.assertIn("Cluster-conditioned Local CSDs", fig_a_v1_src)
        self.assertNotIn("np.load", fig_a_v1_src)
        self.assertNotIn("np.save", fig_a_v1_src)
        self.assertIn("Figure (b)", fig_b_src)
        self.assertIn("pairwise_cosine.csv", fig_b_src)
        self.assertIn("does not draw the alignment distribution", fig_b_src)
        fig_b_v1_src = FIG_B_V1.read_text(encoding="utf-8")
        self.assertIn("Figure (b) v1", fig_b_v1_src)
        self.assertIn("pairwise_cosine_v1.csv", fig_b_v1_src)
        self.assertIn("does not overwrite the original Figure (b)", fig_b_v1_src)
        self.assertIn("does not draw the alignment distribution", fig_b_v1_src)
        self.assertNotIn("ax.text(", fig_b_v1_src)
        self.assertNotIn("np.load", fig_b_v1_src)
        self.assertNotIn("np.save", fig_b_v1_src)
        self.assertNotIn("np.load", fig_a_src)
        self.assertNotIn("np.save", fig_a_src)
        self.assertNotIn("np.load", fig_b_src)
        self.assertNotIn("np.save", fig_b_src)
        fig_c_src = FIG_C.read_text(encoding="utf-8")
        self.assertIn("Figure (c)", fig_c_src)
        self.assertIn("token_pairwise_cosine_hist.csv", fig_c_src)
        self.assertIn("does not draw the heatmap", fig_c_src)
        self.assertIn("does not draw the alignment distribution", fig_c_src)
        self.assertNotIn("np.load", fig_c_src)
        self.assertNotIn("np.save", fig_c_src)

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            hist = data_dir / "alignment_hist.csv"
            pairwise = data_dir / "pairwise_cosine.csv"
            token_hist = data_dir / "token_pairwise_cosine_hist.csv"
            with hist.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(
                    ["bin_left", "bin_right", "bin_center", "global_density", "local_density"]
                )
                writer.writerow([-0.25, 0.25, 0.0, 0.8, 0.1])
                writer.writerow([0.25, 0.75, 0.5, 0.4, 1.2])
            with pairwise.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["cluster", "C1", "C2"])
                writer.writerow(["C1", "1.000000", "0.200000"])
                writer.writerow(["C2", "0.200000", "1.000000"])
            with token_hist.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["bin_left", "bin_right", "bin_center", "density"])
                writer.writerow([-0.25, 0.25, 0.0, 0.4])
                writer.writerow([0.25, 0.75, 0.5, 1.6])
                writer.writerow([0.75, 1.25, 1.0, 0.2])

            out_a = data_dir / "fig_a_alignment_distribution"
            out_a_v1 = data_dir / "fig_a_alignment_distribution_v1"
            out_b = data_dir / "fig_b_local_direction_heatmap"
            out_b_v1 = data_dir / "fig_b_local_direction_heatmap_v1"
            out_c = data_dir / "fig_c_pairwise_cosine_distribution"
            a_run = subprocess.run(
                [sys.executable, str(FIG_A), "--csv", str(hist), "--output_stem", str(out_a)],
                cwd=ROOT,
                check=False,
                capture_output=True,
                text=True,
            )
            a_v1_run = subprocess.run(
                [sys.executable, str(FIG_A_V1), "--csv", str(hist), "--output_stem", str(out_a_v1)],
                cwd=ROOT,
                check=False,
                capture_output=True,
                text=True,
            )
            b_run = subprocess.run(
                [sys.executable, str(FIG_B), "--csv", str(pairwise), "--output_stem", str(out_b)],
                cwd=ROOT,
                check=False,
                capture_output=True,
                text=True,
            )
            b_v1_run = subprocess.run(
                [sys.executable, str(FIG_B_V1), "--csv", str(pairwise), "--output_stem", str(out_b_v1)],
                cwd=ROOT,
                check=False,
                capture_output=True,
                text=True,
            )
            c_run = subprocess.run(
                [sys.executable, str(FIG_C), "--csv", str(token_hist), "--output_stem", str(out_c)],
                cwd=ROOT,
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(a_run.returncode, 0, a_run.stderr)
            self.assertEqual(a_v1_run.returncode, 0, a_v1_run.stderr)
            self.assertEqual(b_run.returncode, 0, b_run.stderr)
            self.assertEqual(b_v1_run.returncode, 0, b_v1_run.stderr)
            self.assertEqual(c_run.returncode, 0, c_run.stderr)
            self.assertTrue(out_a.with_suffix(".png").is_file())
            self.assertTrue(out_a_v1.with_suffix(".png").is_file())
            self.assertTrue(out_b.with_suffix(".png").is_file())
            self.assertTrue(out_b_v1.with_suffix(".png").is_file())
            self.assertTrue(out_c.with_suffix(".png").is_file())
            self.assertFalse((data_dir / "fig_exp1.png").exists())


if __name__ == "__main__":
    unittest.main()
