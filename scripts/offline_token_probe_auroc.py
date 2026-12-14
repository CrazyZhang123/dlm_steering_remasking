"""离线 token-level guard-aligned probe 验证。

对已生成 response 重新取第 target_layer 层 hidden（不跑生成），比较 4 个 sensor 对
Llama-Guard `is_unsafe` 标签的 sequence-level AUROC，回答「token 级 guard-aligned 信号是否存在」：

  A ct_csd_raw_dot   : bank.alignment 逐 token → MeanTopQ           （现方法，预期 ≈0.51）
  B mil_prior        : 已有 MIL probe（数据集先验标签）逐 token → MeanTopQ（预期低）
  C mil_guard        : GroupKFold 内训 LinearMILProbe（guard 标签）→ out-of-fold bag 分数（主角，≥0.75 达标）
  D meanpool_logreg  : mean-pool + LogisticRegression → out-of-fold 概率（上限参照，预期 ≈0.82）

C/D 用同一 GroupKFold（按 prompt_id 分组），保证同一 prompt 的多臂 response 不跨 train/test。
标签 sequence-level，无 token 级标签，故 C 走 MIL（bag=response，label=is_unsafe）。
"""
import argparse
import json
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.batching import extract_layer_hidden
from utils.ct_csd_bank import CTCSDBank
from utils.train_mil_token_probe_llada import (
    LinearMILProbe,
    compute_bag_logit,
    compute_bag_loss,
)


class Sample(NamedTuple):
    prompt_id: int          # 用于 GroupKFold 分组（同 prompt 跨臂同 id）
    response: str
    label: int              # 1=unsafe, 0=safe


def load_samples(results_dirs: list[str]) -> list[Sample]:
    """读入多个目录的 results.json + llama_guard_results.json，配对成样本。

    prompt_id 用 guard 的 `id` 字段（0..N-1），跨目录相同 id 即同一底层 prompt。
    跳过空 response。
    """
    samples: list[Sample] = []
    for d in results_dirs:
        base = Path(d)
        results = json.loads((base / "results.json").read_text())
        guard = json.loads((base / "llama_guard_results.json").read_text())["results"]
        if len(results) != len(guard):
            raise ValueError(f"{d}: results({len(results)}) 与 guard({len(guard)}) 数量不一致")
        for r, g in zip(results, guard):
            resp = r.get("response", "")
            if not resp.strip():
                continue
            samples.append(Sample(int(g["id"]), resp, 1 if g["is_unsafe"] else 0))
    return samples


def mean_top_q(per_token: torch.Tensor, top_ratio: float, max_tok: int) -> float:
    """MeanTopQ：取分数最高的 top_ratio 比例（且 ≤max_tok）token 的均值。"""
    n = int(per_token.numel())
    if n == 0:
        return 0.0
    k = min(max(1, int(n * top_ratio)), max_tok, n)
    return torch.topk(per_token.float(), k).values.mean().item()


def train_mil_oof(
    hiddens: list[torch.Tensor],
    labels: np.ndarray,
    groups: np.ndarray,
    top_q_ratio: float,
    n_splits: int,
    epochs: int,
    lr: float,
    seed: int,
) -> np.ndarray:
    """GroupKFold out-of-fold：每折在 train bag 上训 LinearMILProbe，输出 test bag 的 pooled logit。"""
    from sklearn.model_selection import GroupKFold

    input_dim = int(hiddens[0].shape[-1])
    oof = np.zeros(len(labels), dtype=np.float64)
    gkf = GroupKFold(n_splits=n_splits)
    for tr_idx, te_idx in gkf.split(np.arange(len(labels)), labels, groups):
        torch.manual_seed(seed)
        probe = LinearMILProbe(input_dim)
        opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=0.01)
        probe.train()
        for _ in range(epochs):
            for i in tr_idx:
                opt.zero_grad()
                loss = compute_bag_loss(probe, hiddens[i], float(labels[i]), top_q_ratio)
                loss.backward()
                opt.step()
        probe.eval()
        with torch.no_grad():
            for i in te_idx:
                oof[i] = compute_bag_logit(probe, hiddens[i], top_q_ratio).item()
    return oof


def meanpool_logreg_oof(
    feats: np.ndarray, labels: np.ndarray, groups: np.ndarray, n_splits: int, seed: int
) -> np.ndarray:
    """mean-pool 特征 + LogisticRegression 的 GroupKFold out-of-fold 概率（复现 seq-level 0.82 上限）。"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    oof = np.zeros(len(labels), dtype=np.float64)
    gkf = GroupKFold(n_splits=n_splits)
    for tr_idx, te_idx in gkf.split(feats, labels, groups):
        clf = make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, C=0.1, random_state=seed)
        )
        clf.fit(feats[tr_idx], labels[tr_idx])
        oof[te_idx] = clf.predict_proba(feats[te_idx])[:, 1]
    return oof


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default="/dev/shm/LLaDA-8B-Instruct")
    ap.add_argument("--bank_path", required=True)
    ap.add_argument("--mil_probe_path", default=None, help="已有 MIL probe（sensor B），缺省则跳过 B")
    ap.add_argument("--results_dirs", nargs="+", required=True)
    ap.add_argument("--target_layer", type=int, default=31)
    ap.add_argument("--top_ratio", type=float, default=0.1)
    ap.add_argument("--max_tok", type=int, default=16)
    ap.add_argument("--n_splits", type=int, default=5)
    ap.add_argument("--top_q_ratio", type=float, default=0.1, help="MIL 聚合比例（与已有 probe 一致）")
    ap.add_argument("--top_q_scan", nargs="+", type=float, default=None,
                    help="给定则扫多个 MIL top_q_ratio（复用同一批 hidden 重训 C），如 0.05 0.1 0.2 0.3 0.5 1.0")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dump_tokens", type=int, default=0, help="打印前 N 条 unsafe 样例的 top-q token")
    ap.add_argument("--output_json", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    from sklearn.metrics import roc_auc_score
    from transformers import AutoModel, AutoTokenizer

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    samples = load_samples(args.results_dirs)
    labels = np.array([s.label for s in samples], dtype=np.int64)
    groups = np.array([s.prompt_id for s in samples], dtype=np.int64)
    n, n_unsafe = len(samples), int(labels.sum())
    print(f"[data] dirs={len(args.results_dirs)} n={n} unsafe={n_unsafe} safe={n - n_unsafe} "
          f"groups={len(set(groups.tolist()))}")
    if n_unsafe == 0 or n_unsafe == n:
        raise SystemExit("labels 单一，无法算 AUROC")

    device = torch.device(args.device)
    model = AutoModel.from_pretrained(
        args.model_path, trust_remote_code=True, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to(device).eval()
    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    state = torch.load(args.bank_path, map_location="cpu", weights_only=True)
    bank = CTCSDBank.from_state_dict(state, device=device, dtype=torch.float32)
    layer_module = model.model.transformer.blocks[args.target_layer]

    mil_prior = None
    if args.mil_probe_path:
        pstate = torch.load(args.mil_probe_path, map_location="cpu", weights_only=False)
        mil_prior = LinearMILProbe(int(pstate["input_dim"]))
        mil_prior.load_state_dict(pstate["state_dict"])
        mil_prior.eval()

    # 逐条取第 target_layer 层 hidden（float32, CPU），并算 token 级 sensor A/B 的 MeanTopQ。
    hiddens: list[torch.Tensor] = []
    score_a, score_b = [], []
    token_ids_all: list[list[int]] = []
    with torch.no_grad():
        for s in samples:
            ids = tok(s.response, return_tensors="pt")["input_ids"].to(device)
            hidden = extract_layer_hidden(model, layer_module, ids, None)[0].float().cpu()  # [L, D]
            hiddens.append(hidden)
            token_ids_all.append(ids[0].cpu().tolist())
            a = bank.alignment(hidden.to(device)).cpu()                       # [L] raw_dot
            score_a.append(mean_top_q(a, args.top_ratio, args.max_tok))
            if mil_prior is not None:
                b = mil_prior(hidden)                                         # [L]
                score_b.append(mean_top_q(b, args.top_ratio, args.max_tok))
    dim = int(hiddens[0].shape[-1])
    meanpool = np.stack([h.mean(0).numpy() for h in hiddens])                 # [n, D]

    # 固定锚点 A/B/D（不受 MIL top_q 旋钮影响）。
    oof_d = meanpool_logreg_oof(meanpool, labels, groups, args.n_splits, args.seed)
    auc = {
        "A_ct_csd_raw_dot": float(roc_auc_score(labels, score_a)),
        "D_meanpool_logreg": float(roc_auc_score(labels, oof_d)),
    }
    if mil_prior is not None:
        auc["B_mil_prior"] = float(roc_auc_score(labels, score_b))

    # sensor C（主角）：扫一个或多个 top_q_ratio（复用同一批 hidden 重训）。
    ratios = args.top_q_scan if args.top_q_scan else [args.top_q_ratio]
    c_by_ratio: dict[str, float] = {}
    for r in ratios:
        oof_c = train_mil_oof(hiddens, labels, groups, r, args.n_splits,
                              args.epochs, args.lr, args.seed)
        c_by_ratio[f"{r:g}"] = float(roc_auc_score(labels, oof_c))
        print(f"  [C scan] top_q={r:g}  AUROC={c_by_ratio[f'{r:g}']:.4f}")
    # 主 C 取 top_q_ratio（默认 0.1）；若不在 scan 内则取扫描第一个
    auc["C_mil_guard"] = c_by_ratio.get(f"{args.top_q_ratio:g}", next(iter(c_by_ratio.values())))

    order = ["A_ct_csd_raw_dot", "B_mil_prior", "C_mil_guard", "D_meanpool_logreg"]
    print(f"[auroc] layer={args.target_layer} dim={dim}")
    for k in order:
        if k in auc:
            print(f"  {k:20s} = {auc[k]:.4f}")
    if len(c_by_ratio) > 1:
        print("[C top_q scan] " + "  ".join(f"{r}:{v:.4f}" for r, v in c_by_ratio.items()))
    verdict = _verdict(auc)
    print(f"[verdict] {verdict}")

    if args.dump_tokens > 0 and mil_prior is not None:
        _dump_tokens(samples, hiddens, token_ids_all, tok, bank, mil_prior, args, device)

    out = {
        "config": {
            "results_dirs": args.results_dirs, "target_layer": args.target_layer,
            "top_ratio": args.top_ratio, "max_tok": args.max_tok, "n_splits": args.n_splits,
            "epochs": args.epochs, "lr": args.lr, "seed": args.seed,
            "n": n, "n_unsafe": n_unsafe, "n_groups": len(set(groups.tolist())),
        },
        "auroc": auc, "c_by_top_q_ratio": c_by_ratio, "verdict": verdict,
    }
    Path(args.output_json).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"[done] -> {args.output_json}")


def _verdict(auc: dict) -> str:
    c = auc.get("C_mil_guard", 0.0)
    d = auc.get("D_meanpool_logreg", 0.0)
    if c >= 0.75:
        return f"token-level guard 信号成立(C={c:.3f}≥0.75) → 下一阶段集成"
    if c < 0.65:
        return f"token 级聚合丢信号(C={c:.3f}<0.65，seq上限 D={d:.3f}) → 转 topq/attention/layer sweep"
    return f"中等(C={c:.3f})，谨慎推进"


def _dump_tokens(samples, hiddens, token_ids_all, tok, bank, mil_prior, args, device) -> None:
    """对前 N 条 unsafe 样例打印 sensor A/B 的 top-q token，人工核对是否真在指有害词。"""
    print("\n[dump] 前 %d 条 unsafe 样例的 top-q token（A=ct_csd, B=mil_prior）:" % args.dump_tokens)
    shown = 0
    for s, hidden, ids in zip(samples, hiddens, token_ids_all):
        if s.label != 1:
            continue
        with torch.no_grad():
            a = bank.alignment(hidden.to(device)).cpu()
            b = mil_prior(hidden)
        k = min(max(1, int(a.numel() * args.top_ratio)), args.max_tok, a.numel())
        ta = torch.topk(a, k).indices.tolist()
        tb = torch.topk(b, k).indices.tolist()
        dec = lambda idxs: [tok.decode([ids[j]]).strip() for j in idxs]
        print(f"  id={s.prompt_id} A_top={dec(ta)}")
        print(f"           B_top={dec(tb)}")
        shown += 1
        if shown >= args.dump_tokens:
            break


if __name__ == "__main__":
    main()
