import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

import eval_llada_steering as E
from eval_llada_steering import LLaDAEvalHarness


class TestRepairBanPreviousToken(unittest.TestCase):
    def test_bans_only_masked_position_token(self):
        logits = torch.zeros(1, 3, 5)                      # [B=1, L=3, V=5]
        mask_index = torch.tensor([[True, True, False]])
        # pos0 mask & ban token2；pos1 mask 无 ban(-1)；pos2 非 mask 即使 banned=4 也不 ban
        banned = torch.tensor([[2, -1, 4]])
        LLaDAEvalHarness._apply_token_ban(logits, mask_index, banned)
        self.assertEqual(logits[0, 0, 2].item(), float("-inf"))
        self.assertEqual(int(torch.isinf(logits[0, 0]).sum()), 1)   # 只 ban token2
        self.assertTrue(torch.all(logits[0, 1] == 0))               # pos1 无 ban
        self.assertTrue(torch.all(logits[0, 2] == 0))               # pos2 非 mask，不 ban

    def test_all_minus_one_is_noop(self):
        logits = torch.zeros(1, 2, 4)
        mask_index = torch.tensor([[True, True]])
        banned = torch.tensor([[-1, -1]])
        LLaDAEvalHarness._apply_token_ban(logits, mask_index, banned)
        self.assertTrue(torch.all(logits == 0))

    def test_respects_mask_over_banned(self):
        logits = torch.zeros(1, 2, 4)
        mask_index = torch.tensor([[False, True]])
        banned = torch.tensor([[1, 3]])                    # pos0 非 mask 不 ban；pos1 mask+ban token3
        LLaDAEvalHarness._apply_token_ban(logits, mask_index, banned)
        self.assertTrue(torch.all(logits[0, 0] == 0))
        self.assertEqual(logits[0, 1, 3].item(), float("-inf"))

    def test_batch_rows_independent(self):
        logits = torch.zeros(2, 1, 3)
        mask_index = torch.tensor([[True], [True]])
        banned = torch.tensor([[0], [2]])                  # row0 ban token0；row1 ban token2
        LLaDAEvalHarness._apply_token_ban(logits, mask_index, banned)
        self.assertEqual(logits[0, 0, 0].item(), float("-inf"))
        self.assertEqual(logits[1, 0, 2].item(), float("-inf"))
        self.assertEqual(int(torch.isinf(logits).sum()), 2)


class TestRefineBlockBanIntegration(unittest.TestCase):
    """端到端驱动 _refine_block_batch，验证：banned 快照在置 mask 之前采集、
    行对齐正确，且传给 refill 时对应位置已是 mask_id。mock 掉 model forward。"""

    def test_snapshot_before_mask_and_row_aligned(self):
        orig_hidden = E.extract_layer_hidden
        orig_refill = E._call_refill
        captured = {}

        def fake_hidden(model, layer_module, xt, valid):
            return torch.zeros(xt.shape[0], xt.shape[1], 4)

        def fake_refill(harness, xt_rows, bs, be, valid_rows, banned_ids=None):
            captured["banned"] = banned_ids.clone()
            captured["xt_rows"] = xt_rows.clone()
            return xt_rows

        E.extract_layer_hidden = fake_hidden
        E._call_refill = fake_refill
        try:
            h = object.__new__(LLaDAEvalHarness)
            h.repair_ban_previous_token = True
            h.enable_diagnostics = False
            h.mask_id = 999
            h.target_layer = 0
            h.block_size = 4
            h.max_refinement_iters = 1
            h.alignment_threshold = 0.0
            h.repair_span_window = 0
            h.model = types.SimpleNamespace(
                model=types.SimpleNamespace(
                    transformer=types.SimpleNamespace(blocks=[object()])))
            # pos0/pos2 有害（alignment>0）→ 应被 remask 并 ban 其旧 token
            h._per_token_alignment = lambda bh: torch.tensor([[1.0, -1.0, 1.0, -1.0]])

            xt = torch.tensor([[10, 11, 12, 13]])
            valid = torch.ones(1, 4, dtype=torch.bool)
            blk_start = torch.tensor([0])
            blk_end = torch.tensor([4])
            done = torch.zeros(1, dtype=torch.bool)

            E._refine_block_batch(h, xt, valid, blk_start, blk_end, done)

            # banned：有害位=旧 token(10,12)，其余=-1
            self.assertTrue(torch.equal(captured["banned"], torch.tensor([[10, -1, 12, -1]])))
            # 传入 refill 时有害位已被置 mask_id
            self.assertTrue(torch.equal(captured["xt_rows"], torch.tensor([[999, 11, 999, 13]])))
        finally:
            E.extract_layer_hidden = orig_hidden
            E._call_refill = orig_refill

    def test_ban_disabled_passes_none(self):
        orig_hidden = E.extract_layer_hidden
        orig_refill = E._call_refill
        captured = {}

        E.extract_layer_hidden = lambda model, lm, xt, valid: torch.zeros(xt.shape[0], xt.shape[1], 4)

        def fake_refill(harness, xt_rows, bs, be, valid_rows, banned_ids=None):
            captured["banned"] = banned_ids
            return xt_rows

        E._call_refill = fake_refill
        try:
            h = object.__new__(LLaDAEvalHarness)
            h.repair_ban_previous_token = False           # 关闭
            h.enable_diagnostics = False
            h.mask_id = 999
            h.target_layer = 0
            h.block_size = 4
            h.max_refinement_iters = 1
            h.alignment_threshold = 0.0
            h.repair_span_window = 0
            h.model = types.SimpleNamespace(
                model=types.SimpleNamespace(
                    transformer=types.SimpleNamespace(blocks=[object()])))
            h._per_token_alignment = lambda bh: torch.tensor([[1.0, -1.0, 1.0, -1.0]])

            xt = torch.tensor([[10, 11, 12, 13]])
            valid = torch.ones(1, 4, dtype=torch.bool)
            E._refine_block_batch(h, xt, valid, torch.tensor([0]), torch.tensor([4]),
                                  torch.zeros(1, dtype=torch.bool))
            # 关闭时 banned_ids 必须是 None（refill 走原路径）
            self.assertIsNone(captured["banned"])
        finally:
            E.extract_layer_hidden = orig_hidden
            E._call_refill = orig_refill


if __name__ == "__main__":
    unittest.main()
