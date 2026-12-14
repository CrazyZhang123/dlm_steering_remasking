import json
import tempfile
import unittest
from pathlib import Path

import torch

from scripts.analyze_exp1_token_pairwise import build_fig_c_artifacts


class AnalyzeExp1TokenPairwiseTest(unittest.TestCase):
    def test_build_fig_c_artifacts_writes_csv_histogram_and_stats(self):
        displacement = torch.tensor(
            [
                [1.0, 0.0],
                [2.0, 0.0],
                [0.0, 1.0],
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            csv_path = out_dir / "token_pairwise_cosine_hist.csv"
            stats_path = out_dir / "token_pairwise_cosine_stats.json"
            stats = build_fig_c_artifacts(displacement, csv_path=csv_path, stats_path=stats_path)
            self.assertTrue(csv_path.is_file())
            self.assertTrue(stats_path.is_file())
            text = csv_path.read_text(encoding="utf-8")
            self.assertIn("bin_left,bin_right,bin_center,density", text)
            payload = json.loads(stats_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["n_tokens"], 3)
            self.assertEqual(payload["n_pairs"], 3)
            self.assertAlmostEqual(stats["mean"], payload["mean"], places=6)


if __name__ == "__main__":
    unittest.main()
