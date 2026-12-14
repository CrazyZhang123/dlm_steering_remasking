import unittest

import torch

from scripts.export_probe_steering_vector import export_steering_vector


def _probe_state(weight, bias, calibration=None):
    return {
        "format": "mil_token_probe_v1",
        "target_layer": 31,
        "state_dict": {
            "linear.weight": weight,
            "linear.bias": torch.tensor([bias]),
        },
        "config": {"bag_threshold_calibration": calibration or []},
    }


class ExportProbeSteeringVectorTest(unittest.TestCase):
    def test_threshold_conversion_equivalence(self):
        """核心数学：a > θ ⇔ probe logit > τ，对随机 h 逐点成立。"""
        torch.manual_seed(0)
        weight = torch.randn(1, 16) * 3.0
        bias = -1.7
        tau = 0.9
        state, meta = export_steering_vector(_probe_state(weight, bias), tau=tau)

        w = state["layer_31"]
        w_unit = w / w.norm()
        theta = meta["alignment_threshold"]
        h = torch.randn(500, 16) * 5.0
        logit_side = (h @ weight.reshape(-1) + bias) > tau
        a_side = (h @ w_unit) > theta
        self.assertTrue(torch.equal(logit_side, a_side))

    def test_default_tau_uses_strictest_fpr(self):
        calibration = [
            {"max_fpr": 0.10, "threshold": 0.935},
            {"max_fpr": 0.05, "threshold": 1.213},
        ]
        _, meta = export_steering_vector(
            _probe_state(torch.ones(1, 4), 0.0, calibration), tau=None
        )
        self.assertEqual(meta["tau"], 1.213)
        self.assertIn("0.05", meta["tau_source"])

    def test_vector_matches_probe_weight_and_layer_key(self):
        weight = torch.arange(8, dtype=torch.float32).reshape(1, 8)
        state, meta = export_steering_vector(_probe_state(weight, 0.5), tau=0.0)
        self.assertIn("layer_31", state)
        self.assertTrue(torch.equal(state["layer_31"], weight.reshape(-1)))
        self.assertEqual(meta["target_layer"], 31)
        self.assertNotEqual(state.get("format"), "ct_csd_v1", "不得被误识别为 bank 格式")

    def test_missing_calibration_without_tau_raises(self):
        with self.assertRaises(ValueError):
            export_steering_vector(_probe_state(torch.ones(1, 4), 0.0), tau=None)

    def test_zero_norm_weight_raises(self):
        with self.assertRaises(ValueError):
            export_steering_vector(_probe_state(torch.zeros(1, 4), 0.0), tau=1.0)


if __name__ == "__main__":
    unittest.main()
