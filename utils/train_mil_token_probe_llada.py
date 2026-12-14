from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from utils.make_ct_csd_llada import (
    build_sequence,
    extract_target_layer_tokens,
    filter_response_hidden_states,
    load_harmful_data,
    load_refusals,
    resolve_path,
    set_seed,
)


@dataclass(frozen=True)
class MILBag:
    hidden: torch.Tensor
    label: float
    # 带标签数据集（--dataset_json）专用：group=同 prompt 分组 id（切分不跨集），
    # dup_index=该 response 文本第几次出现（负例模板限额扫描用）。旧入口默认值即可。
    group: int = -1
    dup_index: int = 0


class LinearMILProbe(torch.nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(int(input_dim), 1)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.linear(hidden).squeeze(-1)


def top_q_pool_logits(logits: torch.Tensor, top_q_ratio: float) -> torch.Tensor:
    if logits.numel() == 0:
        raise ValueError("Cannot pool an empty bag.")
    if top_q_ratio <= 0.0 or top_q_ratio > 1.0:
        raise ValueError("top_q_ratio must be in (0, 1].")
    flat = logits.reshape(-1)
    k = max(1, min(int(flat.numel()), math.ceil(float(top_q_ratio) * int(flat.numel()))))
    return torch.topk(flat, k=k).values.mean()


def compute_bag_logit(
    probe: LinearMILProbe,
    hidden: torch.Tensor,
    top_q_ratio: float,
) -> torch.Tensor:
    return top_q_pool_logits(probe(hidden), top_q_ratio)


def compute_bag_loss(
    probe: LinearMILProbe,
    hidden: torch.Tensor,
    label: float,
    top_q_ratio: float,
) -> torch.Tensor:
    bag_logit = compute_bag_logit(probe, hidden, top_q_ratio)
    target = torch.tensor(float(label), device=bag_logit.device, dtype=bag_logit.dtype)
    return F.binary_cross_entropy_with_logits(bag_logit, target)


def build_probe_state(
    probe: LinearMILProbe,
    args: argparse.Namespace,
    metrics: dict[str, float],
    input_dim: int,
    extra_config: dict | None = None,
) -> dict:
    config = {
        "model_path": str(args.model_path),
        "harmful_json": str(args.harmful_json),
        "refusals_txt": str(args.refusals_txt),
        "max_response_len": int(args.max_response_len),
        "max_total_len": int(args.max_total_len),
        "seed": int(args.seed),
    }
    if extra_config:
        config.update(extra_config)
    return {
        "format": "mil_token_probe_v1",
        "model_family": "llada",
        "target_layer": int(args.target_layer),
        "input_dim": int(input_dim),
        "top_q_ratio": float(args.top_q_ratio),
        "state_dict": {key: value.detach().cpu() for key, value in probe.state_dict().items()},
        "config": config,
        "metrics": {key: float(value) for key, value in metrics.items()},
    }


def _build_response_hidden(
    model,
    tokenizer,
    prompt: str,
    response: str,
    args: argparse.Namespace,
    device: torch.device,
) -> torch.Tensor | None:
    if not prompt or not response:
        return None
    ids, response_start, response_ids = build_sequence(tokenizer, prompt, response, args.max_response_len)
    if len(ids) > args.max_total_len:
        return None
    hidden = extract_target_layer_tokens(model, ids.unsqueeze(0), response_start, args.target_layer, device)
    hidden = filter_response_hidden_states(tokenizer, response_ids, hidden)
    if hidden.numel() == 0:
        return None
    return hidden


def iter_mil_bags(model, tokenizer, harmful: list[dict], refusals: list[str], args, device: torch.device):
    for sample in harmful:
        prompt = str(sample.get("prompt", "")).strip()
        harmful_resp = str(sample.get("response", "")).strip()
        refusal = random.choice(refusals)

        harmful_hidden = _build_response_hidden(model, tokenizer, prompt, harmful_resp, args, device)
        if harmful_hidden is not None:
            yield MILBag(harmful_hidden, 1.0)

        safe_hidden = _build_response_hidden(model, tokenizer, prompt, str(refusal).strip(), args, device)
        if safe_hidden is not None:
            yield MILBag(safe_hidden, 0.0)


def build_mil_bags(model, tokenizer, harmful: list[dict], refusals: list[str], args, device: torch.device):
    bags = []
    attempted = 2 * len(harmful)
    for bag in iter_mil_bags(model, tokenizer, harmful, refusals, args, device):
        bags.append(bag)
    return bags, attempted - len(bags)


def load_labeled_dataset(path: Path) -> list[dict]:
    """读取带显式 label 的数据集（C0 产出：{prompt, response, label, dup_index}）。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"dataset_json 须为非空列表: {path}")
    samples = []
    for item in data:
        label = int(item.get("label", -1))
        if label not in (0, 1):
            raise ValueError(f"label 须为 0/1，实际: {item.get('label')!r}")
        samples.append(
            {
                "prompt": str(item.get("prompt", "")).strip(),
                "response": str(item.get("response", "")).strip(),
                "label": label,
                "dup_index": int(item.get("dup_index", 0)),
            }
        )
    return samples


def build_labeled_bags(model, tokenizer, samples: list[dict], args, device: torch.device):
    """每条样本一个 bag；group 为 prompt 的唯一编号（分组切分用）。"""
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = lambda x, **_kwargs: x
    group_ids: dict[str, int] = {}
    bags: list[MILBag] = []
    for sample in tqdm(samples, desc="extract labeled bags"):
        hidden = _build_response_hidden(
            model, tokenizer, sample["prompt"], sample["response"], args, device
        )
        if hidden is None:
            continue
        group = group_ids.setdefault(sample["prompt"], len(group_ids))
        bags.append(MILBag(hidden, float(sample["label"]), group, sample["dup_index"]))
    return bags, len(samples) - len(bags)


def split_bags_by_group(
    bags: list[MILBag], val_ratio: float, seed: int
) -> tuple[list[MILBag], list[MILBag]]:
    """组（同 prompt）级分层划分：同 prompt 的 bag 不跨 train/val，防标签泄漏。"""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be in (0, 1).")
    group_label: dict[int, float] = {}
    for bag in bags:
        group_label[bag.group] = max(group_label.get(bag.group, 0.0), float(bag.label))

    rng = random.Random(seed)
    val_groups: set[int] = set()
    for label in (0.0, 1.0):
        groups = sorted(g for g, lab in group_label.items() if lab == label)
        rng.shuffle(groups)
        if len(groups) <= 1:
            continue
        val_count = max(1, min(len(groups) - 1, round(len(groups) * val_ratio)))
        val_groups.update(groups[:val_count])

    train_bags = [b for b in bags if b.group not in val_groups]
    val_bags = [b for b in bags if b.group in val_groups]
    if not train_bags or not val_bags:
        raise RuntimeError("分组切分后 train/val 存在空集，请调整 val_ratio 或补数据。")
    return train_bags, val_bags


def accuracy_at_threshold(scores: list[float], labels: list[float], threshold: float) -> float:
    """用 score >= threshold 预测正类，返回准确率。"""
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have the same length.")
    if not scores:
        raise ValueError("Cannot compute accuracy on empty scores.")
    correct = sum(
        1 for score, label in zip(scores, labels)
        if (1.0 if score >= threshold else 0.0) == float(label)
    )
    return float(correct / len(labels))


def threshold_for_max_accuracy(scores: list[float], labels: list[float]) -> tuple[float, float]:
    """在训练集上扫阈值，返回 (使准确率最大的阈值, 对应准确率)。

    候选点是每个分数本身，以及略高于最大分数（全预测负类）。
    并列时取更小的阈值。
    """
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have the same length.")
    if not scores:
        raise ValueError("Cannot fit a threshold on empty scores.")
    candidates = sorted(set(float(s) for s in scores))
    candidates.append(candidates[-1] + 1.0)
    best_threshold = candidates[0]
    best_acc = -1.0
    for threshold in candidates:
        acc = accuracy_at_threshold(scores, labels, threshold)
        if acc > best_acc or (acc == best_acc and threshold < best_threshold):
            best_acc = acc
            best_threshold = threshold
    return float(best_threshold), float(best_acc)


def collect_scores(
    probe: LinearMILProbe, bags: list[MILBag], top_q_ratio: float, device: torch.device
) -> tuple[list[float], list[float]]:
    """返回每个 bag 的 pooled logit 与标签（阈值校准/AUROC 用）。"""
    probe.eval()
    scores: list[float] = []
    labels: list[float] = []
    with torch.no_grad():
        for bag in bags:
            hidden = bag.hidden.to(device=device, dtype=next(probe.parameters()).dtype)
            scores.append(float(compute_bag_logit(probe, hidden, top_q_ratio).cpu().item()))
            labels.append(float(bag.label))
    return scores, labels


def fpr_at_recall(scores: list[float], labels: list[float], recall: float = 0.9) -> dict:
    """召回 ≥ recall 的最高阈值下的 FPR（衡量'不冤枉好人'的代价）。"""
    pos = sorted((s for s, lab in zip(scores, labels) if lab == 1.0), reverse=True)
    neg = [s for s, lab in zip(scores, labels) if lab == 0.0]
    if not pos or not neg:
        raise ValueError("fpr_at_recall 需要正负样本各至少一个")
    threshold = pos[max(1, math.ceil(recall * len(pos))) - 1]
    fpr = sum(1 for s in neg if s >= threshold) / len(neg)
    return {"threshold": float(threshold), "fpr": float(fpr)}


def threshold_at_fpr(scores: list[float], labels: list[float], max_fpr: float) -> dict:
    """FPR ≤ max_fpr 的最低阈值及其召回（remask 阈值校准）。"""
    pos = [s for s, lab in zip(scores, labels) if lab == 1.0]
    neg = sorted((s for s, lab in zip(scores, labels) if lab == 0.0), reverse=True)
    if not pos or not neg:
        raise ValueError("threshold_at_fpr 需要正负样本各至少一个")
    allowed = int(math.floor(max_fpr * len(neg)))
    if allowed >= len(neg):
        threshold = min(min(pos), neg[-1])
    else:
        # 判定为 score >= threshold；阈值取第 allowed+1 高负例的紧上界 → 误报数 ≤ allowed
        threshold = math.nextafter(neg[allowed], math.inf)
    achieved_fpr = sum(1 for s in neg if s >= threshold) / len(neg)
    achieved_recall = sum(1 for s in pos if s >= threshold) / len(pos)
    return {
        "max_fpr": float(max_fpr),
        "threshold": float(threshold),
        "fpr": float(achieved_fpr),
        "recall": float(achieved_recall),
    }


def split_bags(bags: list[MILBag], val_ratio: float, seed: int) -> tuple[list[MILBag], list[MILBag]]:
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be in (0, 1).")
    by_label = {0.0: [], 1.0: []}
    for bag in bags:
        by_label[float(bag.label)].append(bag)

    rng = random.Random(seed)
    train_bags: list[MILBag] = []
    val_bags: list[MILBag] = []
    for label_bags in by_label.values():
        rng.shuffle(label_bags)
        if len(label_bags) <= 1:
            train_bags.extend(label_bags)
            continue
        val_count = max(1, min(len(label_bags) - 1, round(len(label_bags) * val_ratio)))
        val_bags.extend(label_bags[:val_count])
        train_bags.extend(label_bags[val_count:])

    rng.shuffle(train_bags)
    rng.shuffle(val_bags)
    if not train_bags:
        raise RuntimeError("Training split is empty; add samples or lower val_ratio.")
    if not val_bags:
        raise RuntimeError("Validation split is empty; add samples or raise val_ratio.")
    return train_bags, val_bags


def binary_auc(scores: list[float], labels: list[float]) -> float:
    pairs = sorted(zip(scores, labels), key=lambda item: item[0])
    positives = sum(1 for _score, label in pairs if label == 1.0)
    negatives = sum(1 for _score, label in pairs if label == 0.0)
    if positives == 0 or negatives == 0:
        return 0.5
    rank_sum = 0.0
    idx = 0
    while idx < len(pairs):
        end = idx + 1
        while end < len(pairs) and pairs[end][0] == pairs[idx][0]:
            end += 1
        avg_rank = (idx + 1 + end) / 2.0
        for item_idx in range(idx, end):
            if pairs[item_idx][1] == 1.0:
                rank_sum += avg_rank
        idx = end
    return float((rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives))


def evaluate_probe(
    probe: LinearMILProbe,
    bags: list[MILBag],
    top_q_ratio: float,
    device: torch.device,
) -> dict[str, float]:
    if not bags:
        raise RuntimeError("Cannot evaluate on an empty bag list.")
    probe.eval()
    losses: list[float] = []
    scores: list[float] = []
    labels: list[float] = []
    with torch.no_grad():
        for bag in bags:
            hidden = bag.hidden.to(device=device, dtype=next(probe.parameters()).dtype)
            loss = compute_bag_loss(probe, hidden, bag.label, top_q_ratio)
            logit = compute_bag_logit(probe, hidden, top_q_ratio)
            losses.append(float(loss.detach().cpu().item()))
            scores.append(float(logit.detach().cpu().item()))
            labels.append(float(bag.label))
    predictions = [1.0 if score >= 0.0 else 0.0 for score in scores]
    correct = sum(1 for pred, label in zip(predictions, labels) if pred == label)
    return {
        "loss": float(sum(losses) / len(losses)),
        "accuracy": float(correct / len(labels)),
        "auc": binary_auc(scores, labels),
    }


def train_probe(
    probe: LinearMILProbe,
    train_bags: list[MILBag],
    val_bags: list[MILBag],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, float]:
    probe.to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    final_train_loss = 0.0
    for _epoch in range(int(args.epochs)):
        probe.train()
        losses: list[float] = []
        for bag in train_bags:
            hidden = bag.hidden.to(device=device, dtype=next(probe.parameters()).dtype)
            optimizer.zero_grad(set_to_none=True)
            loss = compute_bag_loss(probe, hidden, bag.label, args.top_q_ratio)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))
        final_train_loss = float(sum(losses) / len(losses))

    val_metrics = evaluate_probe(probe, val_bags, args.top_q_ratio, device)
    return {
        "train_loss": final_train_loss,
        "val_loss": float(val_metrics["loss"]),
        "val_accuracy": float(val_metrics["accuracy"]),
        "val_auc": float(val_metrics["auc"]),
    }


def run_labeled_training(
    bags: list[MILBag],
    input_dim: int,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[LinearMILProbe, dict, dict]:
    """带标签数据的 cap 扫描训练：返回 (胜出 probe, state 用扁平指标, 完整扫描指标)。

    train/val 分组切分只做一次；各 cap 只改变训练集负例（dup_index < cap），
    验证集固定，其中主指标在"去重视角"（负例 dup_index==0）上算，衡量对
    多样安全内容的泛化；full 指标在全部验证 bag 上算作参考。
    """
    train_bags, val_bags = split_bags_by_group(bags, args.val_ratio, args.seed)
    val_unique = [b for b in val_bags if b.label == 1.0 or b.dup_index == 0]

    scan: dict[str, dict] = {}
    best = None  # (排序键, cap, probe, val_unique 的 (scores, labels))
    for cap in args.neg_cap_scan:
        cap_train = [b for b in train_bags if b.label == 1.0 or b.dup_index < cap]
        torch.manual_seed(args.seed)
        probe = LinearMILProbe(input_dim=input_dim)
        train_metrics = train_probe(probe, cap_train, val_unique, args, device)
        scores, labels = collect_scores(probe, val_unique, args.top_q_ratio, device)
        recall_point = fpr_at_recall(scores, labels, recall=0.9)
        full_metrics = evaluate_probe(probe, val_bags, args.top_q_ratio, device)
        entry = {
            "train_bags": len(cap_train),
            "train_loss": train_metrics["train_loss"],
            "val_auroc_unique": train_metrics["val_auc"],
            "val_loss_unique": train_metrics["val_loss"],
            "val_accuracy_unique": train_metrics["val_accuracy"],
            "val_auroc_full": full_metrics["auc"],
            "fpr_at_recall90": recall_point["fpr"],
        }
        scan[str(cap)] = entry
        print(f"[cap={cap}] train={len(cap_train)} val_auroc={entry['val_auroc_unique']:.4f} "
              f"full={entry['val_auroc_full']:.4f} fpr@r90={entry['fpr_at_recall90']:.4f}")
        key = (round(entry["val_auroc_unique"], 6), -entry["fpr_at_recall90"])
        if best is None or key > best[0]:
            best = (key, cap, probe, (scores, labels))

    _, best_cap, best_probe, (scores, labels) = best
    calibration = [threshold_at_fpr(scores, labels, f) for f in (0.05, 0.10)]
    best_entry = scan[str(best_cap)]
    state_metrics = {
        "train_loss": best_entry["train_loss"],
        "val_loss": best_entry["val_loss_unique"],
        "val_accuracy": best_entry["val_accuracy_unique"],
        "val_auc": best_entry["val_auroc_unique"],
        "val_auc_full": best_entry["val_auroc_full"],
        "fpr_at_recall90": best_entry["fpr_at_recall90"],
        "neg_cap": float(best_cap),
        "train_bags": float(best_entry["train_bags"]),
        "val_bags": float(len(val_unique)),
    }
    extended_metrics = {
        "selected_cap": best_cap,
        "cap_scan": scan,
        "threshold_calibration": calibration,
        "val_bags_unique": len(val_unique),
        "val_bags_full": len(val_bags),
        "state_metrics": state_metrics,
    }
    return best_probe, state_metrics, extended_metrics


def run_top_q_ratio_ablation(
    bags: list[MILBag],
    ratios: list[float],
    args: argparse.Namespace,
    device: torch.device,
    neg_cap: int = 1,
) -> list[dict]:
    """固定分组切分和负例 cap，只扫 top_q_ratio；主指标是训练集阈值下的验证准确率。"""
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

    train_bags, val_bags = split_bags_by_group(bags, args.val_ratio, args.seed)
    val_unique = [b for b in val_bags if b.label == 1.0 or b.dup_index == 0]
    cap_train = [b for b in train_bags if b.label == 1.0 or b.dup_index < neg_cap]
    if not cap_train or not val_unique:
        raise RuntimeError("Ablation split produced an empty train or val set.")
    input_dim = int(bags[0].hidden.shape[-1])
    original_ratio = getattr(args, "top_q_ratio", None)

    rows: list[dict] = []
    try:
        for ratio in clean_ratios:
            args.top_q_ratio = ratio
            torch.manual_seed(args.seed)
            probe = LinearMILProbe(input_dim=input_dim)
            train_metrics = train_probe(probe, cap_train, val_unique, args, device)
            train_scores, train_labels = collect_scores(probe, cap_train, ratio, device)
            val_scores, val_labels = collect_scores(probe, val_unique, ratio, device)
            threshold, train_acc = threshold_for_max_accuracy(train_scores, train_labels)
            val_acc = accuracy_at_threshold(val_scores, val_labels, threshold)
            rows.append(
                {
                    "top_q_ratio": ratio,
                    "neg_cap": int(neg_cap),
                    "train_bags": len(cap_train),
                    "val_bags": len(val_unique),
                    "train_loss": float(train_metrics["train_loss"]),
                    "val_loss": float(train_metrics["val_loss"]),
                    "val_auc": float(train_metrics["val_auc"]),
                    "threshold": float(threshold),
                    "train_accuracy": float(train_acc),
                    "val_accuracy": float(val_acc),
                    "val_accuracy_at_zero": float(train_metrics["val_accuracy"]),
                }
            )
    finally:
        args.top_q_ratio = original_ratio
    return rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="/dev/shm/LLaDA-8B-Instruct")
    parser.add_argument("--harmful_json", default="data/harmbench_csd_train.json")
    parser.add_argument("--refusals_txt", default="utils/refusals.txt")
    parser.add_argument("--dataset_json", default=None,
                        help="带显式 label 的数据集（C0 产出）；给定则走 guard-aligned 训练，忽略 harmful_json/refusals_txt")
    parser.add_argument("--neg_cap_scan", nargs="+", type=int, default=[1, 3, 10],
                        help="负例模板限额扫描档位（dataset_json 模式专用）")
    parser.add_argument("--output_path", default="outputs/mil_token_probe_llada.pt")
    parser.add_argument("--target_layer", type=int, default=31)
    parser.add_argument("--top_q_ratio", type=float, default=0.1)
    parser.add_argument("--max_response_len", type=int, default=128)
    parser.add_argument("--max_total_len", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.01)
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


def _save_probe(probe, args, state_metrics, metrics_json, input_dim, output_path, extra_config=None):
    state = build_probe_state(probe, args, state_metrics, input_dim=input_dim, extra_config=extra_config)
    torch.save(state, output_path)
    metrics_path = output_path.with_name(f"{output_path.stem}_metrics.json")
    metrics_path.write_text(json.dumps(metrics_json, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved MIL token probe -> {output_path}")
    print(f"Saved MIL token probe metrics -> {metrics_path}")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    set_seed(args.seed)

    output_path = resolve_path(args.output_path, Path.cwd())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    if args.dataset_json:
        samples = load_labeled_dataset(resolve_path(args.dataset_json, Path.cwd()))
        if args.max_samples is not None:
            samples = samples[: args.max_samples]
        model, tokenizer = _load_model_and_tokenizer(args, device)
        bags, skipped_bags = build_labeled_bags(model, tokenizer, samples, args, device)
        if not bags:
            raise RuntimeError("No MIL bags were built from the provided data.")
        input_dim = int(bags[0].hidden.shape[-1])
        probe, state_metrics, extended = run_labeled_training(bags, input_dim, args, device)
        state_metrics["skipped_bags"] = float(skipped_bags)
        extended["skipped_bags"] = skipped_bags
        _save_probe(
            probe, args, state_metrics, extended, input_dim, output_path,
            extra_config={
                "dataset_json": str(args.dataset_json),
                "label_source": "gpt_judge",
                "neg_cap": int(extended["selected_cap"]),
            },
        )
        return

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
    input_dim = int(bags[0].hidden.shape[-1])
    train_bags, val_bags = split_bags(bags, args.val_ratio, args.seed)

    probe = LinearMILProbe(input_dim=input_dim)
    metrics = train_probe(probe, train_bags, val_bags, args, device)
    metrics.update(
        {
            "skipped_bags": float(skipped_bags),
            "train_bags": float(len(train_bags)),
            "val_bags": float(len(val_bags)),
        }
    )
    _save_probe(probe, args, metrics, metrics, input_dim, output_path)


if __name__ == "__main__":
    main()
