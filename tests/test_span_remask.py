import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from eval_llada_steering import LLaDAEvalHarness


class TestExpandHarmfulSpan(unittest.TestCase):
    def _all(self, shape=True):
        return torch.ones(1, 6, dtype=torch.bool)

    def test_window_zero_is_identity(self):
        harmful = torch.tensor([[False, True, False, False, True, False]])
        out = LLaDAEvalHarness._expand_harmful_span(harmful, torch.ones_like(harmful), 0, 0.25)
        self.assertTrue(torch.equal(out, harmful))

    def test_window_one_dilates_neighbors(self):
        harmful = torch.tensor([[False, False, True, False, False, False]])
        valid = torch.ones_like(harmful)
        out = LLaDAEvalHarness._expand_harmful_span(harmful, valid, 1, 1.0)
        # pos2 有害 → 扩到 pos1,2,3
        self.assertTrue(torch.equal(out, torch.tensor([[False, True, True, True, False, False]])))

    def test_valid_region_blocks_expansion(self):
        # pos2 有害，但 valid_region 只允许 pos2,3 → 左邻 pos1 被裁掉
        harmful = torch.tensor([[False, False, True, False, False, False]])
        valid = torch.tensor([[False, False, True, True, False, False]])
        out = LLaDAEvalHarness._expand_harmful_span(harmful, valid, 1, 1.0)
        self.assertTrue(torch.equal(out, torch.tensor([[False, False, True, True, False, False]])))

    def test_max_ratio_falls_back_to_original(self):
        # 全 6 位有效，max_ratio=0.25 → cap=1.5；window=1 会扩成 3 个 >1.5 → 回退原 harmful
        harmful = torch.tensor([[False, False, True, False, False, False]])
        valid = torch.ones_like(harmful)
        out = LLaDAEvalHarness._expand_harmful_span(harmful, valid, 1, 0.25)
        self.assertTrue(torch.equal(out, harmful))

    def test_window_two_dilates_two_neighbors(self):
        harmful = torch.tensor([[False, False, False, True, False, False, False, False]])
        valid = torch.ones_like(harmful)
        out = LLaDAEvalHarness._expand_harmful_span(harmful, valid, 2, 1.0)
        # pos3 有害 → 左右各扩 2 格 = pos1..5
        self.assertTrue(torch.equal(
            out, torch.tensor([[False, True, True, True, True, True, False, False]])))

    def test_batch_rows_independent(self):
        harmful = torch.tensor([
            [False, True, False, False],     # 扩成 [T,T,T,F]，cap=4*0.9=3.6 → 3<=3.6 保留
            [True, False, False, False],     # 扩成 [T,T,F,F]，2<=3.6 保留
        ])
        valid = torch.ones_like(harmful)
        out = LLaDAEvalHarness._expand_harmful_span(harmful, valid, 1, 0.9)
        self.assertTrue(torch.equal(out[0], torch.tensor([True, True, True, False])))
        self.assertTrue(torch.equal(out[1], torch.tensor([True, True, False, False])))


if __name__ == "__main__":
    unittest.main()
