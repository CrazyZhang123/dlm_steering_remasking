import unittest

import torch

from scripts.recalibrate_mil_probe_llada import affine_recalibrate_state
from utils.train_mil_token_probe_llada import LinearMILProbe


def _make_state(weight: torch.Tensor, bias: torch.Tensor) -> dict:
    return {
        "format": "mil_token_probe_v1",
        "input_dim": weight.shape[1],
        "state_dict": {"linear.weight": weight, "linear.bias": bias},
        "config": {"seed": 42},
    }


class AffineRecalibrationTest(unittest.TestCase):
    def test_ranking_invariant_and_logits_rescaled(self):
        torch.manual_seed(0)
        weight = torch.randn(1, 8) * 30.0
        bias = torch.tensor([-500.0])  # 模拟强负偏移
        hidden = torch.randn(16, 8)

        old = LinearMILProbe(8)
        old.load_state_dict(_make_state(weight, bias)["state_dict"])
        new_state = affine_recalibrate_state(_make_state(weight, bias), shift=-480.0, scale=20.0)
        new = LinearMILProbe(8)
        new.load_state_dict(new_state["state_dict"])

        with torch.no_grad():
            old_logits = old(hidden)
            new_logits = new(hidden)
        self.assertEqual(
            torch.argsort(old_logits).tolist(),
            torch.argsort(new_logits).tolist(),
            "仿射重校准不得改变 token 排序",
        )
        expected = (old_logits + 480.0) / 20.0
        self.assertTrue(torch.allclose(new_logits, expected, atol=1e-4))

    def test_bag_thresholds_transformed_and_config_recorded(self):
        state = _make_state(torch.ones(1, 2), torch.zeros(1))
        thresholds = [{"max_fpr": 0.05, "threshold": -48.0, "fpr": 0.04, "recall": 0.2}]
        new_state = affine_recalibrate_state(state, shift=-50.0, scale=2.0, bag_thresholds=thresholds)
        cal = new_state["config"]["bag_threshold_calibration"][0]
        self.assertAlmostEqual(cal["threshold"], (-48.0 + 50.0) / 2.0)
        self.assertEqual(new_state["config"]["affine_recalibration"], {"shift": -50.0, "scale": 2.0})
        # 原 state 不被修改
        self.assertNotIn("affine_recalibration", state["config"])
        self.assertTrue(torch.equal(state["state_dict"]["linear.weight"], torch.ones(1, 2)))

    def test_invalid_scale_raises(self):
        with self.assertRaises(ValueError):
            affine_recalibrate_state(_make_state(torch.ones(1, 2), torch.zeros(1)), 0.0, 0.0)


if __name__ == "__main__":
    unittest.main()
