import json
import tempfile
import unittest
from pathlib import Path

import torch

from utils.exp1_token_geometry import (
    alignment_summary,
    concentration_ratio,
    cosine_alignment,
    displacements,
    global_direction_from_centers,
    pairwise_cosine,
    summarize_token_geometry,
    token_pairwise_cosine_histogram,
    write_alignment_distribution_figure,
    write_direction_heatmap_figure,
    write_exp1_tables,
    write_token_pairwise_hist_csv,
)


class Exp1TokenGeometryTest(unittest.TestCase):
    def test_orthogonal_clusters_recover_expected_alignment_and_concentration(self):
        safe_mean = torch.zeros(2)
        hidden = torch.tensor(
            [
                [1.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [0.0, 1.0],
            ]
        )
        cluster_ids = torch.tensor([0, 0, 1, 1])
        local_vectors = torch.tensor(
            [
                [1.0, 0.0],
                [0.0, 1.0],
            ]
        )
        centers = local_vectors.clone()
        cluster_sizes = torch.tensor([2, 2])

        d = displacements(hidden, safe_mean)
        v_global = global_direction_from_centers(centers, cluster_sizes, safe_mean)
        a_global = cosine_alignment(d, v_global)
        a_local = cosine_alignment(d, local_vectors[cluster_ids])

        self.assertTrue(torch.allclose(v_global, torch.tensor([0.5, 0.5])))
        self.assertTrue(torch.allclose(a_global, torch.full((4,), 0.5**0.5), atol=1e-6))
        self.assertTrue(torch.allclose(a_local, torch.ones(4), atol=1e-6))
        self.assertAlmostEqual(float(concentration_ratio(d)), 0.5**0.5, places=6)
        self.assertAlmostEqual(
            float(concentration_ratio(d[cluster_ids == 0])),
            1.0,
            places=6,
        )

        pairwise = pairwise_cosine(local_vectors)
        self.assertAlmostEqual(float(pairwise[0, 1]), 0.0, places=6)

        payload = summarize_token_geometry(
            hidden=hidden,
            cluster_ids=cluster_ids,
            safe_mean=safe_mean,
            local_vectors=local_vectors,
            cluster_sizes=cluster_sizes,
            centers=centers,
            tau=0.5,
        )
        self.assertAlmostEqual(payload["alignment"]["global"]["mean"], 0.5**0.5, places=6)
        self.assertAlmostEqual(payload["alignment"]["local"]["mean"], 1.0, places=6)
        self.assertAlmostEqual(payload["concentration"]["global"], 0.5**0.5, places=6)
        self.assertAlmostEqual(payload["concentration"]["local_mean"], 1.0, places=6)
        self.assertAlmostEqual(payload["pairwise_local_directions"]["mean_offdiag"], 0.0, places=6)
        self.assertEqual(payload["alignment"]["global"]["n"], 4)
        self.assertAlmostEqual(payload["alignment"]["local"]["frac_gt_tau"], 1.0, places=6)

    def test_alignment_summary_tracks_low_alignment_fraction(self):
        values = torch.tensor([-0.2, 0.1, 0.6, 0.9])
        summary = alignment_summary(values, tau=0.5, low_tau=0.0)
        self.assertAlmostEqual(summary["mean"], float(values.mean()), places=6)
        self.assertAlmostEqual(summary["median"], 0.35, places=6)
        self.assertAlmostEqual(summary["frac_gt_tau"], 0.5, places=6)
        self.assertAlmostEqual(summary["frac_low"], 0.25, places=6)

    def test_figures_and_tables_are_written(self):
        try:
            import matplotlib.pyplot as plt  # noqa: F401
        except ImportError:
            self.skipTest("matplotlib is required to write figures")

        pairwise = torch.tensor(
            [
                [1.0, 0.2, 0.4],
                [0.2, 1.0, 0.3],
                [0.4, 0.3, 1.0],
            ]
        )
        a_global = torch.linspace(-0.2, 0.8, 64)
        a_local = torch.linspace(0.4, 0.95, 64)
        payload = {
            "alignment": {
                "global": alignment_summary(a_global, tau=0.5, low_tau=0.0),
                "local": alignment_summary(a_local, tau=0.5, low_tau=0.0),
            },
            "concentration": {
                "global": 0.31,
                "local_mean": 0.72,
                "per_cluster": [0.8, 0.7, 0.66],
            },
            "pairwise_local_directions": {
                "mean_offdiag": 0.3,
                "median_offdiag": 0.3,
                "min_offdiag": 0.2,
                "max_offdiag": 0.4,
                "cosine_to_global": [0.9, 0.7, 0.5],
            },
            "per_cluster": [
                {
                    "cluster_id": 0,
                    "n": 10,
                    "alignment_to_global_mean": 0.4,
                    "alignment_to_local_mean": 0.8,
                    "concentration": 0.8,
                }
            ],
            "n_tokens": 64,
            "tau": 0.5,
        }

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            heatmap = write_direction_heatmap_figure(pairwise, out_dir / "fig_b_heatmap")
            dist = write_alignment_distribution_figure(
                a_global,
                a_local,
                out_dir / "fig_a_alignment",
            )
            tables = write_exp1_tables(payload, pairwise, out_dir / "tables.md")
            self.assertTrue(heatmap["png"].is_file())
            self.assertTrue(heatmap["pdf"].is_file())
            self.assertTrue(dist["png"].is_file())
            self.assertTrue(dist["pdf"].is_file())
            self.assertTrue(tables.is_file())
            text = tables.read_text(encoding="utf-8")
            self.assertIn("Mean token-direction alignment", text)
            self.assertIn("Direction concentration", text)

    def test_token_pairwise_cosine_histogram_separates_collapsed_and_diverse_directions(self):
        collapsed = torch.tensor(
            [
                [1.0, 0.0],
                [2.0, 0.0],
                [3.0, 0.0],
            ]
        )
        diverse = torch.tensor(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [-1.0, 0.0],
            ]
        )
        collapsed_hist = token_pairwise_cosine_histogram(collapsed, bins=4)
        diverse_hist = token_pairwise_cosine_histogram(diverse, bins=4)
        self.assertEqual(collapsed_hist["n_tokens"], 3)
        self.assertEqual(collapsed_hist["n_pairs"], 3)
        self.assertAlmostEqual(collapsed_hist["mean"], 1.0, places=6)
        self.assertAlmostEqual(diverse_hist["mean"], -1.0 / 3.0, places=6)
        self.assertGreater(collapsed_hist["density"][-1], 0.0)
        self.assertEqual(sum(collapsed_hist["density"][:-1]), 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "token_pairwise_cosine_hist.csv"
            write_token_pairwise_hist_csv(collapsed_hist, path)
            text = path.read_text(encoding="utf-8")
            self.assertIn("bin_left,bin_right,bin_center,density", text)
            self.assertEqual(len(text.strip().splitlines()), 5)


if __name__ == "__main__":
    unittest.main()
