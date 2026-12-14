import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from utils import train_semi_token_probe_llada as trainer
from utils.make_ct_csd_llada import load_mil_probe
from utils.train_mil_token_probe_llada import LinearMILProbe, MILBag


class TokenClassifierTest(unittest.TestCase):
    def test_forward_squeezes_token_and_batched_logits(self):
        probe = trainer.TokenClassifier(input_dim=4, hidden_dim=8, dropout=0.0)
        token_logits = probe(torch.randn(5, 4))
        bag_logits = probe(torch.randn(2, 6, 4))

        self.assertEqual(token_logits.shape, torch.Size([5]))
        self.assertEqual(bag_logits.shape, torch.Size([2, 6]))


class TokenMaskTest(unittest.TestCase):
    def test_safe_tokens_are_negative_and_never_unlabeled(self):
        teacher_prob = torch.tensor([[0.99, 0.80, 0.10], [0.95, 0.20, 0.01]])
        bag_labels = torch.tensor([1.0, 0.0])
        token_mask = torch.tensor([[True, True, True], [True, True, False]])

        pos_mask, neg_mask, unlabeled_mask = trainer.build_token_masks(
            teacher_prob, bag_labels, token_mask, tau_pos=0.9
        )

        self.assertTrue(torch.equal(neg_mask, torch.tensor([[False, False, False], [True, True, False]])))
        self.assertFalse(bool(unlabeled_mask[1].any()))
        self.assertFalse(bool(pos_mask[1].any()))

    def test_harmful_high_confidence_is_positive_rest_unlabeled(self):
        teacher_prob = torch.tensor([[0.91, 0.89, 0.20]])
        bag_labels = torch.tensor([1.0])
        token_mask = torch.ones(1, 3, dtype=torch.bool)

        pos_mask, neg_mask, unlabeled_mask = trainer.build_token_masks(
            teacher_prob, bag_labels, token_mask, tau_pos=0.9
        )

        self.assertTrue(torch.equal(pos_mask, torch.tensor([[True, False, False]])))
        self.assertTrue(torch.equal(unlabeled_mask, torch.tensor([[False, True, True]])))
        self.assertFalse(bool(neg_mask.any()), "harmful bags must not create pseudo-negatives")

    def test_padding_is_excluded_from_all_masks(self):
        teacher_prob = torch.tensor([[0.99, 0.99]])
        bag_labels = torch.tensor([1.0])
        token_mask = torch.tensor([[True, False]])

        pos_mask, neg_mask, unlabeled_mask = trainer.build_token_masks(
            teacher_prob, bag_labels, token_mask, tau_pos=0.9
        )

        self.assertTrue(torch.equal(pos_mask, torch.tensor([[True, False]])))
        self.assertFalse(bool(neg_mask.any()))
        self.assertFalse(bool(unlabeled_mask.any()))


class CollateAndPoolTest(unittest.TestCase):
    def test_collate_bags_pads_hidden_and_mask(self):
        bags = [
            MILBag(torch.ones(2, 3), 1.0),
            MILBag(torch.full((1, 3), 2.0), 0.0),
        ]

        hidden, token_mask, labels = trainer.collate_bags(
            bags, device=torch.device("cpu"), dtype=torch.float32
        )

        self.assertEqual(hidden.shape, torch.Size([2, 2, 3]))
        self.assertTrue(torch.equal(token_mask, torch.tensor([[True, True], [True, False]])))
        self.assertTrue(torch.allclose(labels, torch.tensor([1.0, 0.0])))
        self.assertTrue(torch.allclose(hidden[1, 1], torch.zeros(3)))

    def test_pool_bag_logits_ignores_padding(self):
        logits = torch.tensor([[0.1, 0.9, 8.0], [0.4, 0.0, 0.0]])
        token_mask = torch.tensor([[True, True, False], [True, False, False]])

        pooled = trainer.pool_bag_logits(logits, token_mask, top_q_ratio=0.5)

        self.assertTrue(torch.allclose(pooled, torch.tensor([0.9, 0.4])))


class AugmentAndEmaTest(unittest.TestCase):
    def test_augment_hidden_adds_noise_without_inplace_change(self):
        hidden = torch.zeros(2, 3)
        torch.manual_seed(0)

        augmented = trainer.augment_hidden(hidden, noise_std=0.01)

        self.assertEqual(augmented.shape, hidden.shape)
        self.assertFalse(torch.equal(augmented, hidden))
        self.assertTrue(torch.equal(hidden, torch.zeros(2, 3)))

    def test_update_ema_moves_teacher_toward_student(self):
        student = trainer.TokenClassifier(input_dim=2, hidden_dim=2, dropout=0.0)
        teacher = trainer.TokenClassifier(input_dim=2, hidden_dim=2, dropout=0.0)
        with torch.no_grad():
            for param in student.parameters():
                param.fill_(1.0)
            for param in teacher.parameters():
                param.fill_(0.0)

        trainer.update_ema(student, teacher, momentum=0.9)

        for param in teacher.parameters():
            self.assertTrue(torch.allclose(param, torch.full_like(param, 0.1)))
        for param in student.parameters():
            self.assertTrue(torch.allclose(param, torch.full_like(param, 1.0)))


class SemiLossTest(unittest.TestCase):
    def test_supervised_and_consistency_terms_use_disjoint_masks(self):
        student_logits = torch.tensor([[2.0, -1.0, 0.0], [1.0, -2.0, 3.0]], requires_grad=True)
        teacher_prob = torch.tensor([[0.95, 0.20, 0.10], [0.40, 0.10, 0.20]])
        bag_labels = torch.tensor([1.0, 0.0])
        token_mask = torch.tensor([[True, True, True], [True, True, False]])

        loss, parts = trainer.compute_semi_loss(
            student_logits,
            teacher_prob,
            bag_labels,
            token_mask,
            tau_pos=0.9,
            top_q_ratio=0.5,
            lambda_sup=1.0,
            lambda_bag=1.0,
            lambda_cons=0.1,
        )

        self.assertEqual(loss.shape, torch.Size([]))
        self.assertTrue(loss.requires_grad)
        self.assertGreater(float(parts["n_pos"]), 0.0)
        self.assertGreater(float(parts["n_neg"]), 0.0)
        self.assertGreater(float(parts["n_unlabeled"]), 0.0)
        self.assertEqual(float(parts["n_pos"]) + float(parts["n_neg"]) + float(parts["n_unlabeled"]), 5.0)
        self.assertTrue(torch.isfinite(loss))
        for key in ("loss_sup", "loss_bag", "loss_cons", "loss"):
            self.assertIn(key, parts)

    def test_empty_positive_mask_still_backprops_bag_and_neg_loss(self):
        student_logits = torch.tensor([[0.0, 0.0], [1.0, -1.0]], requires_grad=True)
        teacher_prob = torch.tensor([[0.2, 0.1], [0.3, 0.4]])
        bag_labels = torch.tensor([1.0, 0.0])
        token_mask = torch.ones(2, 2, dtype=torch.bool)

        loss, parts = trainer.compute_semi_loss(
            student_logits,
            teacher_prob,
            bag_labels,
            token_mask,
            tau_pos=0.9,
            top_q_ratio=1.0,
        )

        self.assertEqual(float(parts["n_pos"]), 0.0)
        self.assertGreater(float(parts["n_unlabeled"]), 0.0)
        loss.backward()
        self.assertIsNotNone(student_logits.grad)


class SemiTrainingPipelineTest(unittest.TestCase):
    def _toy_bags(self):
        bags = []
        for idx in range(8):
            hidden = torch.tensor([[4.0, 0.0], [0.0, 1.0], [0.1, 0.2], [0.0, 0.5]])
            bags.append(MILBag(hidden, 1.0, group=idx))
        for idx in range(8, 16):
            hidden = torch.tensor([[0.0, 1.0], [0.1, 0.2], [-0.2, 0.3], [0.0, 0.5]])
            bags.append(MILBag(hidden, 0.0, group=idx))
        return bags

    def test_train_semi_probe_scores_sparse_harmful_token_highest(self):
        bags = self._toy_bags()
        args = argparse.Namespace(
            warmup_epochs=15,
            semi_epochs=10,
            lr=0.05,
            weight_decay=0.0,
            top_q_ratio=0.25,
            tau_pos=0.9,
            ema_momentum=0.9,
            noise_std=0.01,
            lambda_sup=1.0,
            lambda_bag=1.0,
            lambda_cons=0.1,
            hidden_dim=8,
            dropout=0.0,
            bag_batch_size=4,
            seed=0,
        )
        train_bags = bags[:6] + bags[8:14]
        val_bags = bags[6:8] + bags[14:]
        torch.manual_seed(0)

        probe, metrics = trainer.train_semi_probe(
            train_bags, val_bags, args, device=torch.device("cpu")
        )

        scores = torch.sigmoid(probe(train_bags[0].hidden))
        self.assertGreater(float(scores[0]), float(scores[1:].max()))
        self.assertGreaterEqual(metrics["val_auc"], 0.9)
        self.assertIn("warmup_val_auc", metrics)
        self.assertGreater(metrics["n_pos"], 0.0)

    def test_build_probe_state_uses_semi_format(self):
        probe = trainer.TokenClassifier(input_dim=2, hidden_dim=4, dropout=0.0)
        args = argparse.Namespace(
            model_path="/dev/shm/LLaDA-8B-Instruct",
            harmful_json="data/harmbench_csd_train.json",
            refusals_txt="utils/refusals.txt",
            dataset_json=None,
            target_layer=31,
            top_q_ratio=0.1,
            tau_pos=0.9,
            hidden_dim=4,
            dropout=0.0,
            warmup_epochs=5,
            semi_epochs=5,
            ema_momentum=0.999,
            noise_std=0.01,
            lambda_sup=1.0,
            lambda_bag=1.0,
            lambda_cons=0.1,
            max_response_len=128,
            max_total_len=2048,
            seed=42,
        )
        state = trainer.build_semi_probe_state(
            probe, args, {"val_auc": 0.8}, input_dim=2
        )

        self.assertEqual(state["format"], "semi_token_probe_v1")
        self.assertEqual(state["architecture"], "token_classifier_mlp")
        self.assertEqual(state["hidden_dim"], 4)
        self.assertEqual(state["tau_pos"], 0.9)
        self.assertIn("net.0.weight", state["state_dict"])

    def test_load_mil_probe_accepts_semi_checkpoint(self):
        probe = trainer.TokenClassifier(input_dim=3, hidden_dim=4, dropout=0.0)
        args = argparse.Namespace(
            model_path="dummy",
            harmful_json="h.json",
            refusals_txt="r.txt",
            dataset_json=None,
            target_layer=31,
            top_q_ratio=0.1,
            tau_pos=0.9,
            hidden_dim=4,
            dropout=0.0,
            warmup_epochs=1,
            semi_epochs=1,
            ema_momentum=0.999,
            noise_std=0.01,
            lambda_sup=1.0,
            lambda_bag=1.0,
            lambda_cons=0.1,
            max_response_len=128,
            max_total_len=2048,
            seed=0,
        )
        state = trainer.build_semi_probe_state(probe, args, {"val_auc": 1.0}, input_dim=3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "semi.pt"
            torch.save(state, path)
            loaded, loaded_state = load_mil_probe(path, target_layer=31, device=torch.device("cpu"))

        self.assertEqual(loaded_state["format"], "semi_token_probe_v1")
        self.assertEqual(loaded(torch.randn(2, 3)).shape, torch.Size([2]))

    def test_main_saves_semi_probe_with_mocked_bags(self):
        class _LoadableModel:
            def to(self, device):
                return self

            def eval(self):
                return self

        bags = self._toy_bags()
        with tempfile.TemporaryDirectory() as tmp:
            output_path = Path(tmp) / "semi_token_probe_llada.pt"
            harmful_path = Path(tmp) / "harmful.json"
            refusals_path = Path(tmp) / "refusals.txt"
            harmful_path.write_text('[{"prompt": "p", "response": "h"}]', encoding="utf-8")
            refusals_path.write_text("safe\n", encoding="utf-8")
            with patch.object(trainer.AutoTokenizer, "from_pretrained", return_value=object()):
                with patch.object(trainer.AutoModel, "from_pretrained", return_value=_LoadableModel()):
                    with patch.object(trainer, "load_harmful_data", return_value=[{"prompt": "p", "response": "h"}]):
                        with patch.object(trainer, "load_refusals", return_value=["safe"]):
                            with patch.object(trainer, "build_mil_bags", return_value=(bags, 0)):
                                trainer.main(
                                    [
                                        "--model_path", "dummy-model",
                                        "--harmful_json", str(harmful_path),
                                        "--refusals_txt", str(refusals_path),
                                        "--output_path", str(output_path),
                                        "--target_layer", "31",
                                        "--warmup_epochs", "2",
                                        "--semi_epochs", "2",
                                        "--hidden_dim", "8",
                                        "--dropout", "0.0",
                                        "--val_ratio", "0.25",
                                        "--device", "cpu",
                                        "--seed", "0",
                                    ]
                                )
            state = torch.load(output_path, map_location="cpu", weights_only=True)
            metrics = json.loads(output_path.with_name("semi_token_probe_llada_metrics.json").read_text())

        self.assertEqual(state["format"], "semi_token_probe_v1")
        self.assertIn("val_auc", metrics)

    def test_init_probe_path_skips_warmup_and_keeps_linear_architecture(self):
        bags = self._toy_bags()
        train_bags = bags[:6] + bags[8:14]
        val_bags = bags[6:8] + bags[14:]
        linear = LinearMILProbe(input_dim=2)
        with torch.no_grad():
            linear.linear.weight.copy_(torch.tensor([[1.5, 0.0]]))
            linear.linear.bias.zero_()
        with tempfile.TemporaryDirectory() as tmp:
            init_path = Path(tmp) / "old_mil.pt"
            torch.save(
                {
                    "format": "mil_token_probe_v1",
                    "model_family": "llada",
                    "target_layer": 31,
                    "input_dim": 2,
                    "top_q_ratio": 0.25,
                    "state_dict": {k: v.detach().cpu() for k, v in linear.state_dict().items()},
                    "config": {},
                    "metrics": {},
                },
                init_path,
            )
            args = argparse.Namespace(
                init_probe_path=str(init_path),
                target_layer=31,
                warmup_epochs=9,
                semi_epochs=3,
                lr=0.05,
                weight_decay=0.0,
                top_q_ratio=0.25,
                tau_pos=0.9,
                ema_momentum=0.9,
                noise_std=0.0,
                lambda_sup=1.0,
                lambda_bag=1.0,
                lambda_cons=0.1,
                hidden_dim=8,
                dropout=0.0,
                bag_batch_size=4,
                seed=0,
            )
            probe, metrics = trainer.train_semi_probe(
                train_bags, val_bags, args, device=torch.device("cpu")
            )
            state = trainer.build_semi_probe_state(
                probe,
                argparse.Namespace(
                    model_path="dummy",
                    harmful_json="h.json",
                    refusals_txt="r.txt",
                    dataset_json=None,
                    target_layer=31,
                    top_q_ratio=0.25,
                    tau_pos=0.9,
                    hidden_dim=8,
                    dropout=0.0,
                    init_probe_path=str(init_path),
                    warmup_epochs=9,
                    semi_epochs=3,
                    ema_momentum=0.9,
                    noise_std=0.0,
                    lambda_sup=1.0,
                    lambda_bag=1.0,
                    lambda_cons=0.1,
                    max_response_len=128,
                    max_total_len=2048,
                    seed=0,
                ),
                metrics,
                input_dim=2,
            )
            out_path = Path(tmp) / "semi_from_old.pt"
            torch.save(state, out_path)
            loaded, loaded_state = load_mil_probe(out_path, target_layer=31, device=torch.device("cpu"))

        self.assertIsInstance(probe, LinearMILProbe)
        self.assertGreater(metrics["warmup_val_auc"], 0.5)
        self.assertEqual(state["architecture"], "linear_mil")
        self.assertIn("linear.weight", state["state_dict"])
        self.assertEqual(loaded_state["architecture"], "linear_mil")
        self.assertEqual(loaded(torch.randn(2, 2)).shape, torch.Size([2]))

    def test_top_q_mil_semi_ablation_keeps_linear_architecture(self):
        args = argparse.Namespace(
            val_ratio=0.25,
            seed=0,
            epochs=8,
            semi_epochs=2,
            lr=0.05,
            weight_decay=0.0,
            tau_pos=0.9,
            ema_momentum=0.9,
            noise_std=0.0,
            lambda_sup=1.0,
            lambda_bag=1.0,
            lambda_cons=0.1,
            hidden_dim=8,
            dropout=0.0,
            bag_batch_size=4,
            target_layer=31,
        )
        rows = trainer.run_top_q_mil_semi_ablation(
            self._toy_bags(),
            ratios=[0.5, 1.0],
            args=args,
            device=torch.device("cpu"),
            neg_cap=1,
        )
        methods = [(row["method"], row["top_q_ratio"]) for row in rows]
        self.assertEqual(
            methods,
            [("mil", 0.5), ("mil_semi", 0.5), ("mil", 1.0), ("mil_semi", 1.0)],
        )
        for row in rows:
            self.assertEqual(row["architecture_id"], "linear_mil")
            self.assertTrue(str(row["architecture"]).startswith("Linear("))
            self.assertEqual(row["n_params"], 3)
            self.assertIn("val_accuracy", row)
            self.assertIn("val_auc", row)
            self.assertIn("val_accuracy_at_zero", row)


class BagsCacheTest(unittest.TestCase):
    def test_dump_and_load_bags_roundtrip(self):
        bags = [
            trainer.MILBag(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), 1.0, group=7, dup_index=2),
            trainer.MILBag(torch.tensor([[0.5, 0.25]]), 0.0, group=8, dup_index=0),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bags.pt"
            trainer.dump_bags(
                bags,
                path,
                meta={"dataset_json": "data/x.json", "target_layer": 31},
            )
            loaded, meta = trainer.load_bags(path)

        self.assertEqual(meta["dataset_json"], "data/x.json")
        self.assertEqual(len(loaded), 2)
        self.assertEqual(loaded[0].label, 1.0)
        self.assertEqual(loaded[0].group, 7)
        self.assertEqual(loaded[0].dup_index, 2)
        self.assertTrue(torch.equal(loaded[0].hidden, bags[0].hidden))
        self.assertTrue(torch.equal(loaded[1].hidden, bags[1].hidden))


if __name__ == "__main__":
    unittest.main()
