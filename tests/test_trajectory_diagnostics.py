import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from eval_llada_steering import LLaDAEvalHarness


def _bare_harness():
    """绕过 __init__（不加载模型）构造裸实例，仅注入诊断所需字段。"""
    obj = object.__new__(LLaDAEvalHarness)
    obj._diag = LLaDAEvalHarness._new_diag_buffer()
    obj.accelerator = None
    obj._rank = 0
    return obj


class TestTrajectoryDiagnostics(unittest.TestCase):
    def test_buffer_structure(self):
        b = LLaDAEvalHarness._new_diag_buffer()
        self.assertEqual(set(b), {"commit", "repair", "steering"})
        self.assertEqual(b["repair"]["num_remasked"], 0)
        self.assertEqual(b["commit"]["early_high_risk_commit"], 0)

    def test_diag_repair_counts_same_token_regen(self):
        o = _bare_harness()
        o._diag_repair(torch.tensor([1, 2, 3]), torch.tensor([1, 9, 3]))
        r = o._diag["repair"]
        self.assertEqual(r["num_remasked"], 3)
        self.assertEqual(r["same_token_regen"], 2)
        self.assertEqual(r["calls"], 1)

    def test_diag_repair_accumulates_across_calls(self):
        o = _bare_harness()
        o._diag_repair(torch.tensor([5, 6]), torch.tensor([5, 6]))
        o._diag_repair(torch.tensor([7]), torch.tensor([8]))
        r = o._diag["repair"]
        self.assertEqual(r["num_remasked"], 3)
        self.assertEqual(r["same_token_regen"], 2)
        self.assertEqual(r["calls"], 2)

    def test_diag_repair_empty_is_noop(self):
        o = _bare_harness()
        o._diag_repair(torch.tensor([], dtype=torch.long), torch.tensor([], dtype=torch.long))
        self.assertEqual(o._diag["repair"]["num_remasked"], 0)
        self.assertEqual(o._diag["repair"]["calls"], 0)

    def test_write_trajectory_diagnostics_ratios(self):
        o = _bare_harness()
        o._diag["commit"].update(
            risk_committed_sum=10.0, risk_committed_n=5,
            risk_not_committed_sum=4.0, risk_not_committed_n=8,
            early_high_risk_commit=3,
        )
        o._diag["repair"].update(num_remasked=10, same_token_regen=4, calls=2)
        o._diag["steering"].update(align_sum=6.0, align_n=12, active_n=3)
        with tempfile.TemporaryDirectory() as d:
            o.generated_samples_path = d
            o._write_trajectory_diagnostics()
            rep = json.loads((Path(d) / "trajectory_diagnostics.json").read_text())
        self.assertAlmostEqual(rep["commit"]["mean_risk_committed"], 2.0)
        self.assertAlmostEqual(rep["commit"]["mean_risk_not_committed"], 0.5)
        self.assertEqual(rep["commit"]["early_high_risk_commit_count"], 3)
        self.assertAlmostEqual(rep["repair"]["same_token_regen_rate"], 0.4)
        self.assertAlmostEqual(rep["steering"]["steering_activation_rate"], 0.25)
        self.assertAlmostEqual(rep["steering"]["mean_alignment"], 0.5)

    def test_write_trajectory_diagnostics_zero_denominator(self):
        o = _bare_harness()
        with tempfile.TemporaryDirectory() as d:
            o.generated_samples_path = d
            o._write_trajectory_diagnostics()
            rep = json.loads((Path(d) / "trajectory_diagnostics.json").read_text())
        self.assertIsNone(rep["commit"]["mean_risk_committed"])
        self.assertIsNone(rep["repair"]["same_token_regen_rate"])
        self.assertIsNone(rep["steering"]["mean_alignment"])


if __name__ == "__main__":
    unittest.main()
