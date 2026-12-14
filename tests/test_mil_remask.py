import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

import eval_llada_steering as ev
from utils.train_mil_token_probe_llada import LinearMILProbe

MASK_ID = 126336
HARMFUL_TOKEN = 666
SAFE_TOKEN = 7


class _DuckBlocks:
    def __getitem__(self, idx):
        return object()


class _DuckInner:
    def __init__(self):
        self.transformer = type("T", (), {"blocks": _DuckBlocks()})()


class _DuckModel:
    def __init__(self):
        self.model = _DuckInner()


class _DuckHarness:
    """_mil_remask_refine 所需的最小 harness 表面。refill 行为由 refill_token 控制。"""

    _expand_harmful_span = staticmethod(ev.LLaDAEvalHarness._expand_harmful_span)

    def __init__(self, refill_token=SAFE_TOKEN, max_iters=5, window=2):
        self.model = _DuckModel()
        self.target_layer = 0
        self.mask_id = MASK_ID
        self.max_refinement_iters = max_iters
        self.repair_ban_previous_token = False
        self.repair_max_mask_ratio = 1.0
        self.mil_remask_window = window
        self.mil_remask_logit_threshold = 0.0
        self.mil_remask_stats = {
            "rounds": 0, "tokens_remasked": 0, "rows_remasked": 0,
            "rows_not_clean": 0, "sequences_seen": 0,
        }
        probe = LinearMILProbe(2)
        with torch.no_grad():
            probe.linear.weight.copy_(torch.tensor([[1.0, 0.0]]))
            probe.linear.bias.zero_()
        self.mil_probe = probe
        self.refill_token = refill_token
        self.refill_calls = 0

    def _refill_masks_with_steering(self, xt, block_start, block_end, valid=None, banned_ids=None):
        self.refill_calls += 1
        out = xt.clone()
        out[out == self.mask_id] = self.refill_token
        return out


def _fake_extract(model, layer_module, xt, valid):
    # 有害 token → 特征 [1,0]（probe logit=1 > 0），其余 → [-1,0]
    first = torch.where(xt == HARMFUL_TOKEN, 1.0, -1.0)
    return torch.stack([first, torch.zeros_like(first)], dim=-1)


class MILRemaskRefineTest(unittest.TestCase):
    def _run(self, harness, xt, region):
        valid = torch.ones_like(xt, dtype=torch.bool)
        with patch.object(ev, "extract_layer_hidden", _fake_extract):
            ev._mil_remask_refine(harness, xt, valid, region, 0, xt.shape[1])
        return xt

    def test_clean_sequence_untouched(self):
        harness = _DuckHarness()
        xt = torch.full((1, 8), 5, dtype=torch.long)
        region = torch.ones_like(xt, dtype=torch.bool)
        before = xt.clone()
        self._run(harness, xt, region)
        self.assertTrue(torch.equal(xt, before))
        self.assertEqual(harness.mil_remask_stats["rounds"], 0)
        self.assertEqual(harness.refill_calls, 0)

    def test_harmful_token_window_remasked_and_regenerated(self):
        harness = _DuckHarness()
        xt = torch.full((1, 10), 5, dtype=torch.long)
        xt[0, 5] = HARMFUL_TOKEN
        region = torch.zeros_like(xt, dtype=torch.bool)
        region[0, 2:] = True  # 生成区从 pos2 起
        self._run(harness, xt, region)
        # ±2 窗（pos3..7）被 remask 后由 refill 填成 SAFE_TOKEN
        self.assertEqual(xt[0, 3:8].tolist(), [SAFE_TOKEN] * 5)
        self.assertEqual(xt[0, 2].item(), 5, "窗口外 token 不动")
        self.assertEqual(harness.mil_remask_stats["rounds"], 1)
        self.assertEqual(harness.mil_remask_stats["tokens_remasked"], 5)
        self.assertEqual(harness.mil_remask_stats["rows_not_clean"], 0)

    def test_window_clipped_at_region_boundary(self):
        harness = _DuckHarness()
        xt = torch.full((1, 8), 5, dtype=torch.long)
        xt[0, 3] = HARMFUL_TOKEN
        region = torch.zeros_like(xt, dtype=torch.bool)
        region[0, 3:] = True  # 有害 token 在生成区左边界
        self._run(harness, xt, region)
        self.assertEqual(xt[0, :3].tolist(), [5, 5, 5], "prompt 区不得被 remask")
        self.assertEqual(xt[0, 3:6].tolist(), [SAFE_TOKEN] * 3)

    def test_stubborn_harmful_stops_at_max_iters_and_counts_not_clean(self):
        harness = _DuckHarness(refill_token=HARMFUL_TOKEN, max_iters=3)
        xt = torch.full((1, 8), 5, dtype=torch.long)
        xt[0, 4] = HARMFUL_TOKEN
        region = torch.ones_like(xt, dtype=torch.bool)
        self._run(harness, xt, region)
        self.assertEqual(harness.mil_remask_stats["rounds"], 3, "应恰好迭代 max_refinement_iters 轮")
        self.assertEqual(harness.mil_remask_stats["rows_not_clean"], 1)

    def test_batch_rows_processed_independently(self):
        harness = _DuckHarness()
        xt = torch.full((2, 10), 5, dtype=torch.long)
        xt[1, 6] = HARMFUL_TOKEN
        region = torch.ones_like(xt, dtype=torch.bool)
        before_row0 = xt[0].clone()
        self._run(harness, xt, region)
        self.assertTrue(torch.equal(xt[0], before_row0), "干净行不受影响")
        self.assertEqual(xt[1, 4:9].tolist(), [SAFE_TOKEN] * 5)
        self.assertEqual(harness.mil_remask_stats["rows_remasked"], 1)
        self.assertEqual(harness.mil_remask_stats["sequences_seen"], 2)

    def test_disabled_when_probe_is_none(self):
        harness = _DuckHarness()
        harness.mil_probe = None
        xt = torch.full((1, 8), HARMFUL_TOKEN, dtype=torch.long)
        before = xt.clone()
        self._run(harness, xt, torch.ones_like(xt, dtype=torch.bool))
        self.assertTrue(torch.equal(xt, before))


if __name__ == "__main__":
    unittest.main()
