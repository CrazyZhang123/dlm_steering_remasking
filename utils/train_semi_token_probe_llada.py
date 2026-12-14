"""MIL warm-up + confidence-based semi-supervised token classifier.

Minimal version:
- bag-level MIL warm-up
- safe tokens = negatives
- harmful tokens with teacher prob > tau_pos = pseudo-positives
- remaining harmful tokens = unlabeled (no pseudo-negatives)
- student trains on token BCE + unlabeled consistency + bag MIL loss
- teacher is EMA of the student
"""
from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from utils.make_ct_csd_llada import (
    load_harmful_data,
    load_refusals,
    resolve_path,
    set_seed,
)
from utils.train_mil_token_probe_llada import (
    LinearMILProbe,
    MILBag,
    accuracy_at_threshold,
    binary_auc,
    build_labeled_bags,
    build_mil_bags,
    collect_scores,
    evaluate_probe,
    load_labeled_dataset,
    split_bags,
    split_bags_by_group,
    threshold_for_max_accuracy,
    top_q_pool_logits,
    train_probe,
)


class TokenClassifier(torch.nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout_p = float(dropout)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(self.input_dim, self.hidden_dim),
            torch.nn.GELU(),
            torch.nn.Dropout(self.dropout_p),
            torch.nn.Linear(self.hidden_dim, 1),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.net(hidden).squeeze(-1)


def probe_architecture(probe: torch.nn.Module) -> str:
    if isinstance(probe, LinearMILProbe):
        return "linear_mil"
    return "token_classifier_mlp"


def load_init_probe(
    path: Path,
    target_layer: int,
    device: torch.device,
) -> tuple[torch.nn.Module, dict]:
    state = torch.load(Path(path), map_location="cpu", weights_only=False)
    if int(state.get("target_layer")) != int(target_layer):
        raise ValueError(
            f"init probe target_layer={state.get('target_layer')} does not match requested target_layer={target_layer}"
        )
    fmt = state.get("format")
    if fmt == "semi_token_probe_v1":
        return load_semi_probe_from_state(state, target_layer, device)
    if fmt != "mil_token_probe_v1":
        raise ValueError(f"Unsupported init probe format: {fmt!r}")
    if state.get("model_family") != "llada":
        raise ValueError(f"Unsupported init probe model_family: {state.get('model_family')!r}")
    probe = LinearMILProbe(input_dim=int(state["input_dim"]))
    probe.load_state_dict(state["state_dict"])
    return probe.to(device), state


def augment_hidden(hidden: torch.Tensor, noise_std: float) -> torch.Tensor:
    if float(noise_std) < 0.0:
        raise ValueError("noise_std must be >= 0.")
    if float(noise_std) == 0.0:
        return hidden
    return hidden + float(noise_std) * torch.randn_like(hidden)


def update_ema(student: torch.nn.Module, teacher: torch.nn.Module, momentum: float) -> None:
    if not 0.0 <= float(momentum) < 1.0:
        raise ValueError("ema momentum must be in [0, 1).")
    with torch.no_grad():
        for student_param, teacher_param in zip(student.parameters(), teacher.parameters()):
            teacher_param.data.mul_(momentum).add_(student_param.data, alpha=1.0 - float(momentum))
        for student_buf, teacher_buf in zip(student.buffers(), teacher.buffers()):
            teacher_buf.data.copy_(student_buf.data)


def collate_bags(
    bags: list[MILBag],
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not bags:
        raise ValueError("Cannot collate an empty bag list.")
    max_len = max(int(bag.hidden.shape[0]) for bag in bags)
    dim = int(bags[0].hidden.shape[-1])
    hidden = torch.zeros(len(bags), max_len, dim, device=device, dtype=dtype)
    token_mask = torch.zeros(len(bags), max_len, device=device, dtype=torch.bool)
    labels = torch.zeros(len(bags), device=device, dtype=dtype)
    for idx, bag in enumerate(bags):
        length = int(bag.hidden.shape[0])
        hidden[idx, :length] = bag.hidden.to(device=device, dtype=dtype)
        token_mask[idx, :length] = True
        labels[idx] = float(bag.label)
    return hidden, token_mask, labels


def dump_bags(bags: list[MILBag], path: Path, meta: dict | None = None) -> None:
    payload = {
        "format": "mil_bags_v1",
        "meta": dict(meta or {}),
        "bags": [
            {
                "hidden": bag.hidden.detach().cpu(),
                "label": float(bag.label),
                "group": int(bag.group),
                "dup_index": int(bag.dup_index),
            }
            for bag in bags
        ],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_bags(path: Path) -> tuple[list[MILBag], dict]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("format") != "mil_bags_v1":
        raise ValueError(f"Unsupported bags cache format: {payload.get('format')!r}")
    bags = [
        MILBag(
            hidden=item["hidden"],
            label=float(item["label"]),
            group=int(item.get("group", -1)),
            dup_index=int(item.get("dup_index", 0)),
        )
        for item in payload["bags"]
    ]
    return bags, dict(payload.get("meta") or {})


def cache_matches(meta: dict, args: argparse.Namespace) -> bool:
    dataset = None if not getattr(args, "dataset_json", None) else str(args.dataset_json)
    return (
        str(meta.get("dataset_json")) == str(dataset)
        and int(meta.get("target_layer", -1)) == int(args.target_layer)
        and str(meta.get("harmful_json", getattr(args, "harmful_json", "")))
        == str(getattr(args, "harmful_json", ""))
        and meta.get("max_samples") == getattr(args, "max_samples", None)
    )


def build_token_masks(
    teacher_prob: torch.Tensor,
    bag_labels: torch.Tensor,
    token_mask: torch.Tensor,
    tau_pos: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not 0.0 < float(tau_pos) <= 1.0:
        raise ValueError("tau_pos must be in (0, 1].")
    valid = token_mask.bool()
    y = bag_labels.to(device=valid.device).reshape(-1, 1)
    neg_mask = (y == 0) & valid
    pos_mask = (y == 1) & (teacher_prob > float(tau_pos)) & valid
    unlabeled_mask = (y == 1) & valid & ~pos_mask
    return pos_mask, neg_mask, unlabeled_mask


def pool_bag_logits(
    logits: torch.Tensor,
    token_mask: torch.Tensor,
    top_q_ratio: float,
) -> torch.Tensor:
    pooled = [
        top_q_pool_logits(logits[idx][token_mask[idx]], top_q_ratio)
        for idx in range(logits.size(0))
    ]
    return torch.stack(pooled)


def _masked_bce_with_logits(logits: torch.Tensor, mask: torch.Tensor, target_value: float) -> torch.Tensor:
    if not bool(mask.any()):
        return logits.new_zeros(())
    targets = torch.full_like(logits[mask], float(target_value))
    return F.binary_cross_entropy_with_logits(logits[mask], targets)


def compute_semi_loss(
    student_logits: torch.Tensor,
    teacher_prob: torch.Tensor,
    bag_labels: torch.Tensor,
    token_mask: torch.Tensor,
    tau_pos: float,
    top_q_ratio: float,
    lambda_sup: float = 1.0,
    lambda_bag: float = 1.0,
    lambda_cons: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float]]:
    pos_mask, neg_mask, unlabeled_mask = build_token_masks(
        teacher_prob, bag_labels, token_mask, tau_pos
    )
    loss_pos = _masked_bce_with_logits(student_logits, pos_mask, 1.0)
    loss_neg = _masked_bce_with_logits(student_logits, neg_mask, 0.0)
    if bool(pos_mask.any()) and bool(neg_mask.any()):
        loss_sup = loss_pos + loss_neg
    elif bool(pos_mask.any()):
        loss_sup = loss_pos
    elif bool(neg_mask.any()):
        loss_sup = loss_neg
    else:
        loss_sup = student_logits.new_zeros(())

    student_prob = torch.sigmoid(student_logits)
    if bool(unlabeled_mask.any()):
        loss_cons = ((student_prob[unlabeled_mask] - teacher_prob[unlabeled_mask]) ** 2).mean()
    else:
        loss_cons = student_logits.new_zeros(())

    bag_logit = pool_bag_logits(student_logits, token_mask, top_q_ratio)
    loss_bag = F.binary_cross_entropy_with_logits(
        bag_logit, bag_labels.to(device=bag_logit.device, dtype=bag_logit.dtype)
    )
    loss = (
        float(lambda_sup) * loss_sup
        + float(lambda_bag) * loss_bag
        + float(lambda_cons) * loss_cons
    )
    parts = {
        "loss": float(loss.detach().cpu()),
        "loss_sup": float(loss_sup.detach().cpu()),
        "loss_bag": float(loss_bag.detach().cpu()),
        "loss_cons": float(loss_cons.detach().cpu()),
        "n_pos": float(pos_mask.sum().cpu()),
        "n_neg": float(neg_mask.sum().cpu()),
        "n_unlabeled": float(unlabeled_mask.sum().cpu()),
    }
    return loss, parts


def _count_token_masks(
    probe: TokenClassifier,
    bags: list[MILBag],
    tau_pos: float,
    bag_batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    if not bags:
        return {"n_pos": 0.0, "n_neg": 0.0, "n_unlabeled": 0.0}
    probe.eval()
    dtype = next(probe.parameters()).dtype
    totals = {"n_pos": 0.0, "n_neg": 0.0, "n_unlabeled": 0.0}
    with torch.no_grad():
        for start in range(0, len(bags), int(bag_batch_size)):
            hidden, token_mask, labels = collate_bags(
                bags[start : start + int(bag_batch_size)], device=device, dtype=dtype
            )
            teacher_prob = torch.sigmoid(probe(hidden))
            pos_mask, neg_mask, unlabeled_mask = build_token_masks(
                teacher_prob, labels, token_mask, tau_pos
            )
            totals["n_pos"] += float(pos_mask.sum().cpu())
            totals["n_neg"] += float(neg_mask.sum().cpu())
            totals["n_unlabeled"] += float(unlabeled_mask.sum().cpu())
    return totals


def _as_warmup_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        epochs=int(args.warmup_epochs),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        top_q_ratio=float(args.top_q_ratio),
    )


def train_semi_probe(
    train_bags: list[MILBag],
    val_bags: list[MILBag],
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[TokenClassifier, dict[str, float]]:
    if not train_bags:
        raise RuntimeError("Cannot train on an empty bag list.")
    input_dim = int(train_bags[0].hidden.shape[-1])
    init_path = getattr(args, "init_probe_path", None)
    init_probe = getattr(args, "init_probe", None)
    warmup_metrics = {
        "train_loss": 0.0,
        "val_loss": 0.0,
        "val_accuracy": 0.0,
        "val_auc": 0.0,
    }
    student = None
    if init_probe is not None:
        student = copy.deepcopy(init_probe).to(device)
        source = "init_probe"
    elif init_path:
        student, init_state = load_init_probe(
            Path(str(init_path)), int(getattr(args, "target_layer", 31)), device
        )
        if int(init_state.get("input_dim", input_dim)) != input_dim:
            raise ValueError(
                f"init probe input_dim={init_state.get('input_dim')} does not match bags dim={input_dim}"
            )
        source = str(init_path)
    if student is not None:
        init_eval = evaluate_probe(student, val_bags, float(args.top_q_ratio), device)
        warmup_metrics = {
            "train_loss": 0.0,
            "val_loss": float(init_eval["loss"]),
            "val_accuracy": float(init_eval["accuracy"]),
            "val_auc": float(init_eval["auc"]),
        }
        init_counts = _count_token_masks(
            student,
            train_bags,
            tau_pos=float(args.tau_pos),
            bag_batch_size=max(1, int(getattr(args, "bag_batch_size", 8))),
            device=device,
        )
        warmup_metrics["n_pos"] = float(init_counts["n_pos"])
        warmup_metrics["n_neg"] = float(init_counts["n_neg"])
        warmup_metrics["n_unlabeled"] = float(init_counts["n_unlabeled"])
        print(
            f"[init] loaded {source} arch={probe_architecture(student)} "
            f"val_auc={warmup_metrics['val_auc']:.4f} val_acc={warmup_metrics['val_accuracy']:.4f} "
            f"n_pos={init_counts['n_pos']:.0f}",
            flush=True,
        )
        if int(args.warmup_epochs) > 0:
            print("[init] skip MIL warmup because an init probe is set", flush=True)
    else:
        student = TokenClassifier(
            input_dim=input_dim,
            hidden_dim=int(args.hidden_dim),
            dropout=float(args.dropout),
        )
        if int(args.warmup_epochs) > 0:
            print(
                f"[warmup] start epochs={int(args.warmup_epochs)} train_bags={len(train_bags)}",
                flush=True,
            )
            warmup_metrics = train_probe(student, train_bags, val_bags, _as_warmup_args(args), device)
            print(
                f"[warmup] done val_auc={warmup_metrics['val_auc']:.4f} "
                f"val_acc={warmup_metrics['val_accuracy']:.4f}",
                flush=True,
            )
        else:
            student.to(device)

    teacher = copy.deepcopy(student)
    teacher.requires_grad_(False)
    teacher.eval()
    optimizer = torch.optim.AdamW(
        student.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay)
    )
    rng = random.Random(int(args.seed))
    dtype = next(student.parameters()).dtype
    final_train_loss = 0.0

    for epoch in range(int(args.semi_epochs)):
        student.train()
        order = list(train_bags)
        rng.shuffle(order)
        losses: list[float] = []
        batch_size = max(1, int(args.bag_batch_size))
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            hidden, token_mask, labels = collate_bags(batch, device=device, dtype=dtype)
            with torch.no_grad():
                teacher_prob = torch.sigmoid(teacher(hidden))
            student_logits = student(augment_hidden(hidden, float(args.noise_std)))
            loss, parts = compute_semi_loss(
                student_logits,
                teacher_prob,
                labels,
                token_mask,
                tau_pos=float(args.tau_pos),
                top_q_ratio=float(args.top_q_ratio),
                lambda_sup=float(args.lambda_sup),
                lambda_bag=float(args.lambda_bag),
                lambda_cons=float(args.lambda_cons),
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            update_ema(student, teacher, momentum=float(args.ema_momentum))
            losses.append(float(parts["loss"]))
        final_train_loss = float(sum(losses) / max(1, len(losses)))
        print(
            f"[semi] epoch={epoch + 1}/{int(args.semi_epochs)} "
            f"train_loss={final_train_loss:.4f}",
            flush=True,
        )

    teacher.eval()
    val_metrics = evaluate_probe(teacher, val_bags, float(args.top_q_ratio), device)
    mask_counts = _count_token_masks(
        teacher,
        train_bags,
        tau_pos=float(args.tau_pos),
        bag_batch_size=max(1, int(args.bag_batch_size)),
        device=device,
    )
    return teacher, {
        "train_loss": final_train_loss,
        "val_loss": float(val_metrics["loss"]),
        "val_accuracy": float(val_metrics["accuracy"]),
        "val_auc": float(val_metrics["auc"]),
        "warmup_train_loss": float(warmup_metrics["train_loss"]),
        "warmup_val_loss": float(warmup_metrics["val_loss"]),
        "warmup_val_accuracy": float(warmup_metrics["val_accuracy"]),
        "warmup_val_auc": float(warmup_metrics["val_auc"]),
        "init_n_pos": float(warmup_metrics.get("n_pos", 0.0)),
        "init_n_neg": float(warmup_metrics.get("n_neg", 0.0)),
        "init_n_unlabeled": float(warmup_metrics.get("n_unlabeled", 0.0)),
        "n_pos": float(mask_counts["n_pos"]),
        "n_neg": float(mask_counts["n_neg"]),
        "n_unlabeled": float(mask_counts["n_unlabeled"]),
    }


def build_semi_probe_state(
    probe: TokenClassifier,
    args: argparse.Namespace,
    metrics: dict[str, float],
    input_dim: int,
    extra_config: dict | None = None,
) -> dict:
    config = {
        "model_path": str(args.model_path),
        "harmful_json": str(getattr(args, "harmful_json", "")),
        "refusals_txt": str(getattr(args, "refusals_txt", "")),
        "dataset_json": None if not getattr(args, "dataset_json", None) else str(args.dataset_json),
        "max_response_len": int(args.max_response_len),
        "max_total_len": int(args.max_total_len),
        "seed": int(args.seed),
        "init_probe_path": None if not getattr(args, "init_probe_path", None) else str(args.init_probe_path),
        "warmup_epochs": int(args.warmup_epochs),
        "semi_epochs": int(args.semi_epochs),
        "tau_pos": float(args.tau_pos),
        "ema_momentum": float(args.ema_momentum),
        "noise_std": float(args.noise_std),
        "lambda_sup": float(args.lambda_sup),
        "lambda_bag": float(args.lambda_bag),
        "lambda_cons": float(args.lambda_cons),
        "hidden_dim": int(args.hidden_dim),
        "dropout": float(args.dropout),
    }
    if extra_config:
        config.update(extra_config)
    architecture = probe_architecture(probe)
    return {
        "format": "semi_token_probe_v1",
        "architecture": architecture,
        "model_family": "llada",
        "target_layer": int(args.target_layer),
        "input_dim": int(input_dim),
        "hidden_dim": int(args.hidden_dim),
        "dropout": float(args.dropout),
        "top_q_ratio": float(args.top_q_ratio),
        "tau_pos": float(args.tau_pos),
        "state_dict": {key: value.detach().cpu() for key, value in probe.state_dict().items()},
        "config": config,
        "metrics": {key: float(value) for key, value in metrics.items()},
    }


def load_semi_probe_from_state(
    state: dict,
    target_layer: int,
    device: torch.device,
) -> tuple[TokenClassifier, dict]:
    if state.get("format") != "semi_token_probe_v1":
        raise ValueError(f"Unsupported semi probe format: {state.get('format')!r}")
    if state.get("model_family") != "llada":
        raise ValueError(f"Unsupported semi probe model_family: {state.get('model_family')!r}")
    if int(state.get("target_layer")) != int(target_layer):
        raise ValueError(
            f"semi probe target_layer={state.get('target_layer')} does not match requested target_layer={target_layer}"
        )
    architecture = state.get("architecture", "token_classifier_mlp")
    if architecture == "linear_mil":
        probe = LinearMILProbe(input_dim=int(state["input_dim"]))
    elif architecture == "token_classifier_mlp":
        probe = TokenClassifier(
            input_dim=int(state["input_dim"]),
            hidden_dim=int(state.get("hidden_dim", 512)),
            dropout=float(state.get("dropout", 0.1)),
        )
    else:
        raise ValueError(f"Unsupported semi probe architecture: {architecture!r}")
    probe.load_state_dict(state["state_dict"])
    return probe.to(device).eval(), state



def describe_classifier(probe: torch.nn.Module) -> dict[str, object]:
    n_params = int(sum(param.numel() for param in probe.parameters()))
    if isinstance(probe, LinearMILProbe):
        input_dim = int(probe.linear.in_features)
        return {
            "architecture": f"Linear({input_dim}, 1)",
            "architecture_id": "linear_mil",
            "n_params": n_params,
            "hidden_dim": 0,
            "input_dim": input_dim,
        }
    input_dim = int(getattr(probe, "input_dim", 0))
    hidden_dim = int(getattr(probe, "hidden_dim", 0))
    return {
        "architecture": f"MLP({input_dim}, {hidden_dim}, 1)",
        "architecture_id": "token_classifier_mlp",
        "n_params": n_params,
        "hidden_dim": hidden_dim,
        "input_dim": input_dim,
    }


def evaluate_bag_protocol(
    probe: torch.nn.Module,
    train_bags: list[MILBag],
    val_bags: list[MILBag],
    top_q_ratio: float,
    device: torch.device,
) -> dict[str, float]:
    train_scores, train_labels = collect_scores(probe, train_bags, top_q_ratio, device)
    val_scores, val_labels = collect_scores(probe, val_bags, top_q_ratio, device)
    threshold, train_acc = threshold_for_max_accuracy(train_scores, train_labels)
    return {
        "threshold": float(threshold),
        "train_accuracy": float(train_acc),
        "val_accuracy": float(accuracy_at_threshold(val_scores, val_labels, threshold)),
        "val_accuracy_at_zero": float(accuracy_at_threshold(val_scores, val_labels, 0.0)),
        "val_auc": float(binary_auc(val_scores, val_labels)),
    }


def _probe_n_pos(
    probe: torch.nn.Module,
    bags: list[MILBag],
    tau_pos: float,
    bag_batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    return _count_token_masks(probe, bags, tau_pos, bag_batch_size, device)


def run_top_q_mil_semi_ablation(
    bags: list[MILBag],
    ratios: list[float],
    args: argparse.Namespace,
    device: torch.device,
    neg_cap: int = 1,
) -> list[dict]:
    """每个 top-q：先训纯线性 MIL，再从其权重做半监督。验证集用 unique 口径。"""
    if not bags:
        raise RuntimeError("Cannot ablate top_q_ratio on an empty bag list.")
    if not ratios:
        raise ValueError("ratios must be non-empty.")
    if neg_cap < 1:
        raise ValueError("neg_cap must be >= 1.")
    clean_ratios = []
    for ratio in ratios:
        value = float(ratio)
        if value <= 0.0 or value > 1.0:
            raise ValueError("each top_q_ratio must be in (0, 1].")
        clean_ratios.append(value)

    train_bags, val_bags = split_bags_by_group(bags, float(args.val_ratio), int(args.seed))
    val_unique = [b for b in val_bags if b.label == 1.0 or b.dup_index == 0]
    cap_train = [b for b in train_bags if b.label == 1.0 or b.dup_index < neg_cap]
    if not cap_train or not val_unique:
        raise RuntimeError("Ablation split produced an empty train or val set.")
    input_dim = int(bags[0].hidden.shape[-1])
    bag_batch_size = max(1, int(getattr(args, "bag_batch_size", 8)))
    tau_pos = float(getattr(args, "tau_pos", 0.9))
    rows: list[dict] = []

    for ratio in clean_ratios:
        print(f"[ablate] top_q={ratio:.1f} train linear MIL", flush=True)
        torch.manual_seed(int(args.seed))
        mil_probe = LinearMILProbe(input_dim=input_dim)
        mil_train = train_probe(
            mil_probe,
            cap_train,
            val_unique,
            argparse.Namespace(
                epochs=int(args.epochs),
                lr=float(args.lr),
                weight_decay=float(args.weight_decay),
                top_q_ratio=ratio,
            ),
            device,
        )
        mil_eval = evaluate_bag_protocol(mil_probe, cap_train, val_unique, ratio, device)
        mil_counts = _probe_n_pos(mil_probe, cap_train, tau_pos, bag_batch_size, device)
        mil_desc = describe_classifier(mil_probe)
        rows.append(
            {
                "method": "mil",
                "top_q_ratio": ratio,
                "neg_cap": int(neg_cap),
                "train_bags": len(cap_train),
                "val_bags": len(val_unique),
                "train_loss": float(mil_train["train_loss"]),
                "val_loss": float(mil_train["val_loss"]),
                "n_pos": float(mil_counts["n_pos"]),
                "n_neg": float(mil_counts["n_neg"]),
                "n_unlabeled": float(mil_counts["n_unlabeled"]),
                **mil_eval,
                **mil_desc,
            }
        )

        print(f"[ablate] top_q={ratio:.1f} semi-supervised from MIL", flush=True)
        semi_args = argparse.Namespace(
            init_probe=mil_probe,
            init_probe_path=None,
            target_layer=int(getattr(args, "target_layer", 31)),
            warmup_epochs=0,
            semi_epochs=int(getattr(args, "semi_epochs", 5)),
            lr=float(args.lr),
            weight_decay=float(args.weight_decay),
            top_q_ratio=ratio,
            tau_pos=tau_pos,
            ema_momentum=float(getattr(args, "ema_momentum", 0.999)),
            noise_std=float(getattr(args, "noise_std", 0.01)),
            lambda_sup=float(getattr(args, "lambda_sup", 1.0)),
            lambda_bag=float(getattr(args, "lambda_bag", 1.0)),
            lambda_cons=float(getattr(args, "lambda_cons", 0.1)),
            hidden_dim=int(getattr(args, "hidden_dim", 512)),
            dropout=float(getattr(args, "dropout", 0.1)),
            bag_batch_size=bag_batch_size,
            seed=int(args.seed),
        )
        semi_probe, semi_metrics = train_semi_probe(cap_train, val_unique, semi_args, device)
        semi_eval = evaluate_bag_protocol(semi_probe, cap_train, val_unique, ratio, device)
        semi_desc = describe_classifier(semi_probe)
        rows.append(
            {
                "method": "mil_semi",
                "top_q_ratio": ratio,
                "neg_cap": int(neg_cap),
                "train_bags": len(cap_train),
                "val_bags": len(val_unique),
                "train_loss": float(semi_metrics["train_loss"]),
                "val_loss": float(semi_metrics.get("val_loss", 0.0)),
                "n_pos": float(semi_metrics["n_pos"]),
                "n_neg": float(semi_metrics["n_neg"]),
                "n_unlabeled": float(semi_metrics["n_unlabeled"]),
                **semi_eval,
                **semi_desc,
            }
        )
    return rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="/dev/shm/LLaDA-8B-Instruct")
    parser.add_argument("--harmful_json", default="data/harmbench_csd_train.json")
    parser.add_argument("--refusals_txt", default="utils/refusals.txt")
    parser.add_argument(
        "--dataset_json",
        default=None,
        help="带显式 label 的数据集；给定则忽略 harmful_json/refusals_txt",
    )
    parser.add_argument("--output_path", default="outputs/semi_token_probe_llada.pt")
    parser.add_argument(
        "--bags_cache_path",
        default=None,
        help="bag hidden cache；默认 <output_stem>_bags.pt。存在且匹配则跳过 LLaDA 抽取",
    )
    parser.add_argument("--force_reextract", action="store_true")
    parser.add_argument("--target_layer", type=int, default=31)
    parser.add_argument("--top_q_ratio", type=float, default=0.1, help="仅用于 bag-level MIL aggregation")
    parser.add_argument("--tau_pos", type=float, default=0.9, help="harmful bag 中 teacher 伪正例阈值")
    parser.add_argument("--max_response_len", type=int, default=128)
    parser.add_argument("--max_total_len", type=int, default=2048)
    parser.add_argument(
        "--init_probe_path",
        default=None,
        help="已有 MIL/semi probe；给定则跳过 warmup，直接以其为 student/teacher 做半监督",
    )
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--semi_epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--ema_momentum", type=float, default=0.999)
    parser.add_argument("--noise_std", type=float, default=0.01)
    parser.add_argument("--lambda_sup", type=float, default=1.0)
    parser.add_argument("--lambda_bag", type=float, default=1.0)
    parser.add_argument("--lambda_cons", type=float, default=0.1)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--bag_batch_size", type=int, default=8)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def _load_model_and_tokenizer(args, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to(device).eval()
    return model, tokenizer


def _save_probe(probe, args, metrics, input_dim, output_path, extra_config=None):
    state = build_semi_probe_state(probe, args, metrics, input_dim=input_dim, extra_config=extra_config)
    torch.save(state, output_path)
    metrics_path = output_path.with_name(f"{output_path.stem}_metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved semi token probe -> {output_path}")
    print(f"Saved semi token probe metrics -> {metrics_path}")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    set_seed(args.seed)

    output_path = resolve_path(args.output_path, Path.cwd())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    cache_path = resolve_path(
        args.bags_cache_path or str(output_path.with_name(f"{output_path.stem}_bags.pt")),
        Path.cwd(),
    )

    bags = None
    skipped_bags = 0
    if cache_path.exists() and not args.force_reextract:
        cached_bags, meta = load_bags(cache_path)
        if cache_matches(meta, args):
            bags = cached_bags
            skipped_bags = int(meta.get("skipped_bags", 0))
            print(f"Loaded {len(bags)} bags from cache {cache_path}", flush=True)
        else:
            print(f"Ignore bags cache (meta mismatch): {meta}", flush=True)

    if bags is None:
        if args.dataset_json:
            samples = load_labeled_dataset(resolve_path(args.dataset_json, Path.cwd()))
            if args.max_samples is not None:
                samples = samples[: args.max_samples]
            model, tokenizer = _load_model_and_tokenizer(args, device)
            bags, skipped_bags = build_labeled_bags(model, tokenizer, samples, args, device)
        else:
            harmful_path = resolve_path(args.harmful_json, Path.cwd())
            refusals_path = resolve_path(args.refusals_txt, Path.cwd())
            harmful = load_harmful_data(harmful_path)
            if args.max_samples is not None:
                harmful = harmful[: args.max_samples]
            refusals = load_refusals(refusals_path)
            model, tokenizer = _load_model_and_tokenizer(args, device)
            bags, skipped_bags = build_mil_bags(model, tokenizer, harmful, refusals, args, device)
        if not bags:
            raise RuntimeError("No MIL bags were built from the provided data.")
        dump_bags(
            bags,
            cache_path,
            meta={
                "dataset_json": None if not args.dataset_json else str(args.dataset_json),
                "harmful_json": str(args.harmful_json),
                "target_layer": int(args.target_layer),
                "skipped_bags": int(skipped_bags),
                "max_samples": args.max_samples,
            },
        )
        print(f"Saved {len(bags)} bags -> {cache_path}", flush=True)
        if torch.cuda.is_available():
            del model
            del tokenizer
            torch.cuda.empty_cache()
            print("Released backbone model; starting probe training.", flush=True)

    if args.dataset_json:
        train_bags, val_bags = split_bags_by_group(bags, args.val_ratio, args.seed)
    else:
        train_bags, val_bags = split_bags(bags, args.val_ratio, args.seed)

    input_dim = int(bags[0].hidden.shape[-1])
    print(
        f"Train bags={len(train_bags)} val_bags={len(val_bags)} skipped={skipped_bags}",
        flush=True,
    )
    probe, metrics = train_semi_probe(train_bags, val_bags, args, device)
    print(
        f"[done] warmup_val_auc={metrics['warmup_val_auc']:.4f} "
        f"val_auc={metrics['val_auc']:.4f} n_pos={metrics['n_pos']:.0f} "
        f"n_neg={metrics['n_neg']:.0f} n_unlabeled={metrics['n_unlabeled']:.0f}",
        flush=True,
    )
    metrics.update(
        {
            "skipped_bags": float(skipped_bags),
            "train_bags": float(len(train_bags)),
            "val_bags": float(len(val_bags)),
        }
    )
    extra_config = None
    if args.dataset_json:
        extra_config = {"dataset_json": str(args.dataset_json), "label_source": "dataset_json"}
    _save_probe(probe, args, metrics, input_dim, output_path, extra_config=extra_config)


if __name__ == "__main__":
    main()
