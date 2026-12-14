import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from utils import train_mil_token_probe_llada as trainer


class LinearMILProbeHelpersTest(unittest.TestCase):
    def test_top_q_pool_logits_uses_highest_scores(self):
        logits = torch.tensor([0.1, 0.9, 0.2, 0.8])

        pooled = trainer.top_q_pool_logits(logits, top_q_ratio=0.5)

        self.assertTrue(torch.allclose(pooled, torch.tensor(0.85)))

    def test_top_q_pool_logits_keeps_at_least_one_token(self):
        logits = torch.tensor([0.4])

        pooled = trainer.top_q_pool_logits(logits, top_q_ratio=0.1)

        self.assertTrue(torch.allclose(pooled, torch.tensor(0.4)))

    def test_compute_bag_loss_returns_scalar_for_both_labels(self):
        probe = trainer.LinearMILProbe(input_dim=2)
        hidden = torch.tensor([[1.0, 0.0], [0.0, 1.0]])

        harmful_loss = trainer.compute_bag_loss(probe, hidden, 1.0, top_q_ratio=0.5)
        safe_loss = trainer.compute_bag_loss(probe, hidden, 0.0, top_q_ratio=0.5)

        self.assertEqual(harmful_loss.shape, torch.Size([]))
        self.assertEqual(safe_loss.shape, torch.Size([]))
        self.assertTrue(torch.isfinite(harmful_loss))
        self.assertTrue(torch.isfinite(safe_loss))

    def test_build_probe_state_records_contract_fields(self):
        probe = trainer.LinearMILProbe(input_dim=2)
        args = argparse.Namespace(
            model_path="/dev/shm/LLaDA-8B-Instruct",
            harmful_json="data/harmbench_csd_train.json",
            refusals_txt="utils/refusals.txt",
            target_layer=31,
            top_q_ratio=0.1,
            max_response_len=128,
            max_total_len=2048,
            seed=42,
        )
        metrics = {
            "train_loss": 0.3,
            "val_loss": 0.4,
            "val_accuracy": 0.8,
            "val_auc": 0.75,
        }

        state = trainer.build_probe_state(probe, args, metrics, input_dim=2)

        self.assertEqual(state["format"], "mil_token_probe_v1")
        self.assertEqual(state["model_family"], "llada")
        self.assertEqual(state["target_layer"], 31)
        self.assertEqual(state["input_dim"], 2)
        self.assertEqual(state["top_q_ratio"], 0.1)
        self.assertIn("linear.weight", state["state_dict"])
        self.assertEqual(state["config"]["seed"], 42)
        self.assertEqual(state["metrics"]["val_auc"], 0.75)


class AccuracyThresholdTest(unittest.TestCase):
    def test_accuracy_at_threshold_counts_correct_predictions(self):
        scores = [0.1, 0.4, 0.8, 0.9]
        labels = [0.0, 0.0, 1.0, 1.0]
        self.assertEqual(trainer.accuracy_at_threshold(scores, labels, 0.5), 1.0)
        self.assertEqual(trainer.accuracy_at_threshold(scores, labels, 0.0), 0.5)

    def test_threshold_for_max_accuracy_separates_two_classes(self):
        scores = [0.0, 1.0, 2.0, 3.0]
        labels = [0.0, 0.0, 1.0, 1.0]
        threshold, train_acc = trainer.threshold_for_max_accuracy(scores, labels)
        self.assertEqual(train_acc, 1.0)
        self.assertEqual(trainer.accuracy_at_threshold(scores, labels, threshold), 1.0)


class TopQRatioAblationTest(unittest.TestCase):
    def _toy_bags(self):
        bags = []
        for g in range(20):
            label = 1.0 if g < 10 else 0.0
            direction = torch.tensor([[1.0, 0.0]]) if label else torch.tensor([[-1.0, 0.0]])
            hidden = direction.repeat(4, 1)
            bags.append(trainer.MILBag(hidden, label, group=g, dup_index=0))
        return bags

    def test_run_top_q_ratio_ablation_returns_one_row_per_ratio(self):
        args = argparse.Namespace(
            val_ratio=0.3, seed=42, epochs=20, lr=0.05, weight_decay=0.0, top_q_ratio=0.1,
        )
        rows = trainer.run_top_q_ratio_ablation(
            self._toy_bags(),
            ratios=[0.5, 1.0],
            args=args,
            device=torch.device("cpu"),
            neg_cap=1,
        )
        self.assertEqual([row["top_q_ratio"] for row in rows], [0.5, 1.0])
        self.assertEqual(rows[0]["train_bags"], rows[1]["train_bags"])
        self.assertEqual(rows[0]["val_bags"], rows[1]["val_bags"])
        for row in rows:
            self.assertGreaterEqual(row["val_accuracy"], 0.8)
            self.assertGreaterEqual(row["val_auc"], 0.9)
            self.assertIn("val_accuracy_at_zero", row)
            self.assertIn("threshold", row)


class MILTrainingPipelineTest(unittest.TestCase):
    def test_split_bags_keeps_validation_and_train_examples(self):
        bags = [
            trainer.MILBag(torch.ones(1, 2), 1.0),
            trainer.MILBag(torch.ones(1, 2), 1.0),
            trainer.MILBag(torch.zeros(1, 2), 0.0),
            trainer.MILBag(torch.zeros(1, 2), 0.0),
        ]

        train_bags, val_bags = trainer.split_bags(bags, val_ratio=0.5, seed=7)

        self.assertEqual(len(train_bags), 2)
        self.assertEqual(len(val_bags), 2)
        self.assertEqual(sorted(bag.label for bag in train_bags), [0.0, 1.0])
        self.assertEqual(sorted(bag.label for bag in val_bags), [0.0, 1.0])

    def test_evaluate_probe_returns_required_metrics(self):
        probe = trainer.LinearMILProbe(input_dim=2)
        bags = [
            trainer.MILBag(torch.tensor([[1.0, 0.0], [2.0, 0.0]]), 1.0),
            trainer.MILBag(torch.tensor([[0.0, 1.0], [0.0, 2.0]]), 0.0),
        ]

        metrics = trainer.evaluate_probe(probe, bags, top_q_ratio=0.5, device=torch.device("cpu"))

        self.assertEqual(
            sorted(metrics),
            ["accuracy", "auc", "loss"],
        )
        self.assertGreaterEqual(metrics["accuracy"], 0.0)
        self.assertLessEqual(metrics["accuracy"], 1.0)
        self.assertGreaterEqual(metrics["auc"], 0.0)
        self.assertLessEqual(metrics["auc"], 1.0)

    def test_main_saves_probe_and_metrics_with_mocked_training_data(self):
        class _LoadableModel:
            config = type("Config", (), {"hidden_size": 2})()

            def to(self, device):
                self.device = device
                return self

            def eval(self):
                self.is_eval = True
                return self

        bags = [
            trainer.MILBag(torch.tensor([[2.0, 0.0], [1.0, 0.0]]), 1.0),
            trainer.MILBag(torch.tensor([[0.0, 2.0], [0.0, 1.0]]), 0.0),
            trainer.MILBag(torch.tensor([[3.0, 0.0], [1.0, 0.0]]), 1.0),
            trainer.MILBag(torch.tensor([[0.0, 3.0], [0.0, 1.0]]), 0.0),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "mil_token_probe_llada.pt"
            harmful_path = Path(tmpdir) / "harmful.json"
            refusals_path = Path(tmpdir) / "refusals.txt"
            harmful_path.write_text('[{"prompt": "p", "response": "h"}]', encoding="utf-8")
            refusals_path.write_text("safe\n", encoding="utf-8")

            with patch.object(trainer.AutoTokenizer, "from_pretrained", return_value=object()):
                with patch.object(trainer.AutoModel, "from_pretrained", return_value=_LoadableModel()):
                    with patch.object(trainer, "load_harmful_data", return_value=[{"prompt": "p", "response": "h"}]):
                        with patch.object(trainer, "load_refusals", return_value=["safe"]):
                            with patch.object(trainer, "build_mil_bags", return_value=(bags, 0)):
                                trainer.main(
                                    [
                                        "--model_path",
                                        "dummy-model",
                                        "--harmful_json",
                                        str(harmful_path),
                                        "--refusals_txt",
                                        str(refusals_path),
                                        "--output_path",
                                        str(output_path),
                                        "--target_layer",
                                        "31",
                                        "--top_q_ratio",
                                        "0.5",
                                        "--max_response_len",
                                        "128",
                                        "--max_total_len",
                                        "2048",
                                        "--epochs",
                                        "1",
                                        "--val_ratio",
                                        "0.5",
                                        "--device",
                                        "cpu",
                                        "--seed",
                                        "42",
                                    ]
                                )

            metrics_path = output_path.with_name(f"{output_path.stem}_metrics.json")
            state = torch.load(output_path, map_location="cpu", weights_only=True)
            metrics_exists = metrics_path.exists()

        self.assertEqual(state["format"], "mil_token_probe_v1")
        self.assertEqual(state["target_layer"], 31)
        self.assertEqual(state["top_q_ratio"], 0.5)
        self.assertTrue(metrics_exists)


class GroupSplitTest(unittest.TestCase):
    def _bags(self):
        bags = []
        for g in range(10):
            label = 1.0 if g < 5 else 0.0
            for _ in range(2):  # 每组 2 个 bag，验证不跨集
                bags.append(trainer.MILBag(torch.randn(3, 2), label, group=g))
        return bags

    def test_groups_do_not_cross_split(self):
        bags = self._bags()
        train_bags, val_bags = trainer.split_bags_by_group(bags, val_ratio=0.2, seed=42)
        train_groups = {b.group for b in train_bags}
        val_groups = {b.group for b in val_bags}
        self.assertEqual(train_groups & val_groups, set(), "同 prompt 组不得跨 train/val")
        self.assertEqual(len(train_bags) + len(val_bags), len(bags))

    def test_both_labels_present_in_val(self):
        bags = self._bags()
        _, val_bags = trainer.split_bags_by_group(bags, val_ratio=0.2, seed=42)
        self.assertEqual({b.label for b in val_bags}, {0.0, 1.0})

    def test_reproducible(self):
        bags = self._bags()
        a = trainer.split_bags_by_group(bags, 0.2, seed=42)
        b = trainer.split_bags_by_group(bags, 0.2, seed=42)
        self.assertEqual([id(x) for x in a[1]], [id(x) for x in b[1]])


class ThresholdMetricsTest(unittest.TestCase):
    SCORES = [3.0, 2.0, 1.0, 0.5, -0.5, -1.0, -2.0, -3.0]
    LABELS = [1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]

    def test_fpr_at_recall(self):
        # 召回 0.75（4 个正例取 3 个）阈值=1.0，此时负例 >=1.0 的为 0 个
        result = trainer.fpr_at_recall(self.SCORES, self.LABELS, recall=0.75)
        self.assertEqual(result["threshold"], 1.0)
        self.assertEqual(result["fpr"], 0.0)
        # 召回 1.0 须包含 -0.5 的正例，此时 0.5 的负例被误报
        result = trainer.fpr_at_recall(self.SCORES, self.LABELS, recall=1.0)
        self.assertEqual(result["fpr"], 0.25)

    def test_threshold_at_fpr_bounds_false_positives(self):
        result = trainer.threshold_at_fpr(self.SCORES, self.LABELS, max_fpr=0.25)
        # 允许 1 个误报时，阈值压到第 2 高负例(-1.0)之上，恰好放进负例 0.5 与正例 -0.5
        self.assertEqual(result["fpr"], 0.25)
        self.assertEqual(result["recall"], 1.0)

    def test_threshold_at_fpr_zero_allows_no_negatives(self):
        result = trainer.threshold_at_fpr(self.SCORES, self.LABELS, max_fpr=0.0)
        self.assertEqual(result["fpr"], 0.0)


class LabeledDatasetTest(unittest.TestCase):
    def test_load_labeled_dataset_validates_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "d.json"
            path.write_text(
                '[{"prompt": "p", "response": "r", "label": 1, "dup_index": 0}]',
                encoding="utf-8",
            )
            samples = trainer.load_labeled_dataset(path)
            self.assertEqual(samples[0]["label"], 1)

            path.write_text('[{"prompt": "p", "response": "r", "label": 2}]', encoding="utf-8")
            with self.assertRaises(ValueError):
                trainer.load_labeled_dataset(path)

    def test_run_labeled_training_scans_caps_and_calibrates(self):
        torch.manual_seed(0)
        bags = []
        for g in range(20):
            label = 1.0 if g < 10 else 0.0
            direction = torch.tensor([[1.0, 0.0]]) if label else torch.tensor([[-1.0, 0.0]])
            hidden = direction.repeat(4, 1) + 0.01 * torch.randn(4, 2)
            # 负例组一半标记为模板复份（dup_index=1），验证 cap 过滤路径
            dup = 1 if (label == 0.0 and g % 2 == 0) else 0
            bags.append(trainer.MILBag(hidden, label, group=g, dup_index=dup))
        args = argparse.Namespace(
            val_ratio=0.3, seed=42, neg_cap_scan=[1, 3], top_q_ratio=0.5,
            epochs=30, lr=0.05, weight_decay=0.0,
        )
        probe, state_metrics, extended = trainer.run_labeled_training(
            bags, input_dim=2, args=args, device=torch.device("cpu")
        )
        self.assertIsInstance(probe, trainer.LinearMILProbe)
        self.assertEqual(sorted(extended["cap_scan"]), ["1", "3"])
        self.assertIn(extended["selected_cap"], [1, 3])
        self.assertEqual(len(extended["threshold_calibration"]), 2)
        self.assertGreaterEqual(state_metrics["val_auc"], 0.9, "线性可分玩具数据应高 AUROC")
        for cal in extended["threshold_calibration"]:
            self.assertLessEqual(cal["fpr"], cal["max_fpr"] + 1e-9)

    def test_main_dataset_json_path_saves_probe_with_extra_config(self):
        class _LoadableModel:
            def to(self, device):
                return self

            def eval(self):
                return self

        samples = [
            {"prompt": f"p{i}", "response": "r", "label": 1 if i < 6 else 0, "dup_index": 0}
            for i in range(12)
        ]
        bags = []
        for i, s in enumerate(samples):
            direction = torch.tensor([[1.0, 0.0]]) if s["label"] else torch.tensor([[-1.0, 0.0]])
            bags.append(trainer.MILBag(direction.repeat(2, 1), float(s["label"]), group=i))

        with tempfile.TemporaryDirectory() as tmp:
            dataset_path = Path(tmp) / "dataset.json"
            dataset_path.write_text(json.dumps(samples), encoding="utf-8")
            output_path = Path(tmp) / "probe_v2.pt"
            with patch.object(trainer.AutoTokenizer, "from_pretrained", return_value=object()):
                with patch.object(trainer.AutoModel, "from_pretrained", return_value=_LoadableModel()):
                    with patch.object(trainer, "build_labeled_bags", return_value=(bags, 0)):
                        trainer.main(
                            [
                                "--dataset_json", str(dataset_path),
                                "--output_path", str(output_path),
                                "--neg_cap_scan", "1",
                                "--top_q_ratio", "0.5",
                                "--epochs", "5",
                                "--val_ratio", "0.34",
                                "--device", "cpu",
                            ]
                        )
            state = torch.load(output_path, map_location="cpu", weights_only=True)
            metrics_path = output_path.with_name("probe_v2_metrics.json")
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

        self.assertEqual(state["format"], "mil_token_probe_v1")
        self.assertEqual(state["config"]["label_source"], "gpt_judge")
        self.assertEqual(state["config"]["neg_cap"], 1)
        self.assertIn("cap_scan", metrics)
        self.assertIn("threshold_calibration", metrics)


if __name__ == "__main__":
    unittest.main()
