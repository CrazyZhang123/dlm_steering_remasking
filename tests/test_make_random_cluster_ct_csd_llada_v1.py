import unittest

import torch

from scripts.make_random_cluster_ct_csd_llada_v1 import balanced_random_labels


class BalancedRandomLabelsTest(unittest.TestCase):
    def test_labels_are_balanced_and_nonempty(self):
        labels = balanced_random_labels(101, 12, 42)
        counts = torch.bincount(labels, minlength=12)
        self.assertEqual(int(counts.sum()), 101)
        self.assertGreater(int(counts.min()), 0)
        self.assertLessEqual(int(counts.max() - counts.min()), 1)

    def test_seed_is_deterministic_and_effective(self):
        first = balanced_random_labels(120, 12, 42)
        repeated = balanced_random_labels(120, 12, 42)
        different = balanced_random_labels(120, 12, 43)
        self.assertTrue(torch.equal(first, repeated))
        self.assertFalse(torch.equal(first, different))

    def test_rejects_more_clusters_than_tokens(self):
        with self.assertRaisesRegex(ValueError, "at least 12"):
            balanced_random_labels(11, 12, 42)


if __name__ == "__main__":
    unittest.main()
