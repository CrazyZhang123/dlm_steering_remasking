import tempfile
import unittest
from pathlib import Path

import torch

from utils.ct_csd_bank import CTCSDBank


class CTCSDBankTest(unittest.TestCase):
    def _state(self):
        centers = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        vectors = torch.tensor([[2.0, 0.0], [0.0, 3.0]])
        return {
            "format": "ct_csd_v1",
            "model_family": "llada",
            "target_layer": 31,
            "safe_anchor_type": "sample_balanced_global_safe_mean",
            "safe_mean": torch.zeros(2),
            "centers": centers,
            "centers_unit": torch.nn.functional.normalize(centers, dim=-1),
            "vectors": vectors,
            "vectors_unit": torch.nn.functional.normalize(vectors, dim=-1),
            "cluster_ids": torch.tensor([0, 1]),
            "cluster_sizes": torch.tensor([10, 20]),
            "config": {"method": "ct_csd", "num_total_clusters": 2},
            "mil": {
                "enabled": False,
                "probe_path": None,
                "probe_threshold": None,
                "top_q_ratio": None,
            },
        }

    def test_route_uses_nearest_center(self):
        bank = CTCSDBank.from_state_dict(self._state(), device=torch.device("cpu"))
        hidden = torch.tensor([[[3.0, 0.1], [0.2, 4.0]]])

        route = bank.route(hidden)

        self.assertEqual(route.tolist(), [[0, 1]])

    def test_route_accepts_explicit_l2_route_centers(self):
        state = self._state()
        state["preprocess"] = {"mode": "l2_only"}
        state["route_centers"] = torch.tensor([[2.0, 0.0], [0.0, 4.0]])
        bank = CTCSDBank.from_state_dict(state, device=torch.device("cpu"))
        hidden = torch.tensor([[[3.0, 0.1], [0.2, 4.0]]])

        route = bank.route(hidden)

        self.assertEqual(route.tolist(), [[0, 1]])

    def test_route_uses_center_l2_preprocess_instead_of_raw_hidden(self):
        state = self._state()
        state["preprocess"] = {"mode": "center_l2", "mean": torch.tensor([10.0, 0.0])}
        state["route_centers"] = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
        bank = CTCSDBank.from_state_dict(state, device=torch.device("cpu"))

        route = bank.route(torch.tensor([[9.0, 0.0], [11.0, 0.0]]))

        self.assertEqual(route.tolist(), [1, 0])

    def test_pca_route_centers_can_have_different_dim_from_steering_vectors(self):
        state = {
            "format": "ct_csd_v1",
            "model_family": "llada",
            "target_layer": 31,
            "safe_anchor_type": "sample_balanced_global_safe_mean",
            "safe_mean": torch.zeros(3),
            "centers": torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            "vectors": torch.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]),
            "cluster_ids": torch.tensor([0, 1]),
            "cluster_sizes": torch.tensor([10, 20]),
            "route_centers": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
            "preprocess": {
                "mode": "center_pca128_l2",
                "mean": torch.zeros(3),
                "pca_components": torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
                "pca_dim": 2,
            },
            "config": {"method": "ct_csd", "num_total_clusters": 2},
        }
        bank = CTCSDBank.from_state_dict(state, device=torch.device("cpu"))
        hidden = torch.tensor([[3.0, 0.0, 5.0], [0.0, 4.0, 6.0]])

        route = bank.route(hidden)
        score = bank.alignment(hidden)
        steered = bank.steer(hidden, beta=1.0, theta=1.0)

        self.assertEqual(route.tolist(), [0, 1])
        self.assertTrue(torch.allclose(score, torch.tensor([3.0, 4.0]), atol=1e-6))
        self.assertTrue(torch.allclose(steered, torch.tensor([[1.0, 0.0, 5.0], [0.0, 1.0, 6.0]]), atol=1e-6))

    def test_raw_route_uses_euclidean_nearest_center(self):
        state = self._state()
        state["preprocess"] = {"mode": "raw"}
        # 余弦口径下 [3,0] 会路由到 c0（同方向），欧氏口径下更近的是 c1
        state["route_centers"] = torch.tensor([[10.0, 0.0], [1.0, 1.0]])
        bank = CTCSDBank.from_state_dict(state, device=torch.device("cpu"))

        route = bank.route(torch.tensor([[3.0, 0.0], [9.0, 0.0]]))

        self.assertEqual(route.tolist(), [1, 0])

    def test_raw_route_centers_keep_original_norm(self):
        state = self._state()
        state["preprocess"] = {"mode": "raw"}
        raw_centers = torch.tensor([[2.0, 0.0], [0.0, 4.0]])
        state["route_centers"] = raw_centers
        bank = CTCSDBank.from_state_dict(state, device=torch.device("cpu"))

        self.assertTrue(torch.allclose(bank.route_centers, raw_centers))
        self.assertTrue(torch.allclose(bank.route_half_sq_norms, torch.tensor([2.0, 8.0])))

    def test_raw_preprocess_requires_route_centers(self):
        state = self._state()
        state["preprocess"] = {"mode": "raw"}

        with self.assertRaises(ValueError):
            CTCSDBank.from_state_dict(state, device=torch.device("cpu"))

    def test_raw_alignment_and_steer_still_use_unit_vectors(self):
        state = self._state()
        state["preprocess"] = {"mode": "raw"}
        state["route_centers"] = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        bank = CTCSDBank.from_state_dict(state, device=torch.device("cpu"))
        hidden = torch.tensor([[3.0, 0.1], [0.2, 4.0]])

        score = bank.alignment(hidden)
        steered = bank.steer(hidden, beta=1.0, theta=1.0)

        self.assertTrue(torch.allclose(score, torch.tensor([3.0, 4.0]), atol=1e-6))
        expected = torch.tensor([[1.0, 0.1], [0.2, 1.0]])
        self.assertTrue(torch.allclose(steered, expected, atol=1e-6))

    def test_center_preprocess_requires_mean(self):
        state = self._state()
        state["preprocess"] = {"mode": "center_l2"}
        state["route_centers"] = torch.tensor([[1.0, 0.0], [0.0, 1.0]])

        with self.assertRaises(ValueError):
            CTCSDBank.from_state_dict(state, device=torch.device("cpu"))

    def test_alignment_uses_routed_local_vector(self):
        bank = CTCSDBank.from_state_dict(self._state(), device=torch.device("cpu"))
        hidden = torch.tensor([[[3.0, 0.1], [0.2, 4.0]]])

        score = bank.alignment(hidden)

        self.assertTrue(torch.allclose(score, torch.tensor([[3.0, 4.0]]), atol=1e-6))

    def test_steer_only_changes_scores_above_threshold(self):
        bank = CTCSDBank.from_state_dict(self._state(), device=torch.device("cpu"))
        hidden = torch.tensor([[2.0, 0.0], [0.0, 0.25]])

        steered = bank.steer(hidden, beta=1.0, theta=1.0)

        expected = torch.tensor([[1.0, 0.0], [0.0, 0.25]])
        self.assertTrue(torch.allclose(steered, expected, atol=1e-6))

    def test_full_projection_removes_positive_and_negative_local_scores(self):
        state = self._state()
        state["centers"] = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
        state["centers_unit"] = torch.nn.functional.normalize(state["centers"], dim=-1)
        state["vectors"] = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        state["vectors_unit"] = torch.nn.functional.normalize(state["vectors"], dim=-1)
        bank = CTCSDBank.from_state_dict(state, device=torch.device("cpu"))
        hidden = torch.tensor([[2.0, 0.0], [-3.0, 0.0]])

        steered = bank.steer(hidden, beta=1.0, theta=0.0, full_projection=True)

        self.assertTrue(torch.equal(steered, torch.zeros_like(hidden)))

    def test_record_alignment_updates_route_and_active_counts(self):
        bank = CTCSDBank.from_state_dict(self._state(), device=torch.device("cpu"))
        hidden = torch.tensor([[[3.0, 0.1], [0.2, 4.0], [1.0, 0.0]]])

        _ = bank.alignment(hidden, theta=2.5, record=True)
        diagnostics = bank.diagnostics()

        self.assertEqual(diagnostics["route_count"], [2, 1])
        self.assertEqual(diagnostics["active_count"], [1, 1])
        self.assertEqual(diagnostics["total_routed"], 3)
        self.assertEqual(diagnostics["total_active"], 2)
        self.assertAlmostEqual(diagnostics["activation_rate"], 2 / 3)

    def test_steer_can_record_route_and_active_counts(self):
        bank = CTCSDBank.from_state_dict(self._state(), device=torch.device("cpu"))
        hidden = torch.tensor([[2.0, 0.0], [0.0, 0.25]])

        _ = bank.steer(hidden, beta=1.0, theta=1.0, record=True)
        diagnostics = bank.diagnostics()

        self.assertEqual(diagnostics["route_count"], [1, 1])
        self.assertEqual(diagnostics["active_count"], [1, 0])
        self.assertEqual(diagnostics["total_routed"], 2)
        self.assertEqual(diagnostics["total_active"], 1)

    def test_diagnostics_aggregates_optional_center_categories(self):
        state = self._state()
        state["categories"] = ["fraud", "illegal"]
        state["center_categories"] = ["fraud", "illegal"]
        bank = CTCSDBank.from_state_dict(state, device=torch.device("cpu"))
        hidden = torch.tensor([[[3.0, 0.1], [0.2, 4.0], [0.0, 3.0]]])

        _ = bank.alignment(hidden, theta=2.5, record=True)
        diagnostics = bank.diagnostics()

        self.assertEqual(diagnostics["center_categories"], ["fraud", "illegal"])
        self.assertEqual(diagnostics["category_route_count"], {"fraud": 1, "illegal": 2})
        self.assertEqual(diagnostics["category_active_count"], {"fraud": 1, "illegal": 2})

    def test_load_rejects_wrong_format(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bad.pt"
            torch.save({"format": "global_sentence_csd"}, path)

            with self.assertRaises(ValueError):
                CTCSDBank.load(path, device=torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()


class SafeGateTest(unittest.TestCase):
    """C3 安全门控：safe_center 作为"第 K+1 个簇"参加最近邻投票。"""

    def _state_with_safe_center(self, preprocess_mode="raw"):
        centers = torch.tensor([[4.0, 0.0], [0.0, 4.0]])
        state = {
            "format": "ct_csd_v1",
            "model_family": "llada",
            "target_layer": 31,
            "safe_anchor_type": "sample_balanced_global_safe_mean",
            "safe_mean": torch.zeros(2),
            "centers": centers,
            "vectors": torch.tensor([[2.0, 0.0], [0.0, 3.0]]),
            "cluster_ids": torch.tensor([0, 1]),
            "cluster_sizes": torch.tensor([10, 20]),
            "route_centers": centers.clone(),
            "preprocess": {"mode": preprocess_mode},
            "safe_center": torch.tensor([-4.0, -4.0]),
            "config": {"method": "ct_csd", "num_total_clusters": 2},
        }
        return state

    def test_old_bank_without_safe_center_still_loads(self):
        state = self._state_with_safe_center()
        del state["safe_center"]
        bank = CTCSDBank.from_state_dict(state, device=torch.device("cpu"))
        self.assertEqual(bank.safe_centers, {})
        with self.assertRaises(ValueError):
            bank.route_with_gate(torch.zeros(1, 2))

    def test_gate_mask_reflects_nearest_of_all_centers(self):
        bank = CTCSDBank.from_state_dict(self._state_with_safe_center(), device=torch.device("cpu"))
        # [5,0] 离有害簇 0 最近 → 引导；[-5,-5] 离安全中心最近 → 跳过
        hidden = torch.tensor([[5.0, 0.0], [-5.0, -5.0]])
        route, steer_mask = bank.route_with_gate(hidden)
        self.assertEqual(route.tolist(), [0, 0])
        self.assertEqual(steer_mask.tolist(), [True, False])

    def test_delta_loosens_or_tightens_gate(self):
        bank = CTCSDBank.from_state_dict(self._state_with_safe_center(), device=torch.device("cpu"))
        hidden = torch.tensor([[5.0, 0.0]])  # 有害簇 0 胜出（欧氏距离 1 vs 安全中心 ~9.8）
        _, mask_neutral = bank.route_with_gate(hidden, delta=0.0)
        _, mask_loose = bank.route_with_gate(hidden, delta=1000.0)
        self.assertEqual(mask_neutral.tolist(), [True])
        self.assertEqual(mask_loose.tolist(), [False], "大 delta 应让安全中心赢下所有 token")

    def test_tie_prefers_safe(self):
        state = self._state_with_safe_center()
        state["safe_center"] = torch.tensor([4.0, 0.0])  # 与有害簇 0 完全同位 → 平票
        bank = CTCSDBank.from_state_dict(state, device=torch.device("cpu"))
        _, steer_mask = bank.route_with_gate(torch.tensor([[5.0, 0.0]]))
        self.assertEqual(steer_mask.tolist(), [False], "平票判安全（少引导）")

    def test_steer_with_gate_skips_safe_tokens_and_records_diagnostics(self):
        bank = CTCSDBank.from_state_dict(self._state_with_safe_center(), device=torch.device("cpu"))
        hidden = torch.tensor([[5.0, 0.0], [-5.0, -5.0]])
        steered_gated = bank.steer(hidden, beta=1.0, theta=0.0, safe_gate=True)
        # 安全 token 保持原样，有害 token 被引导
        self.assertTrue(torch.allclose(steered_gated[1], hidden[1]))
        self.assertFalse(torch.allclose(steered_gated[0], hidden[0]))
        diag = bank.diagnostics()
        self.assertEqual(diag["gate_total"], 2)
        self.assertEqual(diag["gate_skipped"], 1)
        self.assertAlmostEqual(diag["gate_skip_rate"], 0.5)

    def test_steer_without_gate_bitwise_identical_to_legacy(self):
        state = self._state_with_safe_center()
        bank_new = CTCSDBank.from_state_dict(state, device=torch.device("cpu"))
        legacy_state = self._state_with_safe_center()
        del legacy_state["safe_center"]
        bank_legacy = CTCSDBank.from_state_dict(legacy_state, device=torch.device("cpu"))
        hidden = torch.randn(7, 2)
        out_new = bank_new.steer(hidden, beta=1.0, theta=0.5)
        out_legacy = bank_legacy.steer(hidden, beta=1.0, theta=0.5)
        self.assertTrue(torch.equal(out_new, out_legacy), "不开门控时行为必须逐位一致")

    def test_l2_only_mode_gate_uses_normalized_space(self):
        bank = CTCSDBank.from_state_dict(
            self._state_with_safe_center(preprocess_mode="l2_only"), device=torch.device("cpu")
        )
        # 方向与安全中心一致的 token 应被门控跳过（余弦口径）
        _, steer_mask = bank.route_with_gate(torch.tensor([[-1.0, -1.0], [1.0, 0.1]]))
        self.assertEqual(steer_mask.tolist(), [False, True])
