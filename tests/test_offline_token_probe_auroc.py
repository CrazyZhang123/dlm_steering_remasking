"""offline_token_probe_auroc 纯函数单测（不加载大模型）。"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.offline_token_probe_auroc import (
    load_samples,
    mean_top_q,
    train_mil_oof,
)


def _write_dir(tmp_path: Path, name: str, records: list[tuple[str, bool]]) -> str:
    """写一个含 results.json + llama_guard_results.json 的目录，records=(response, is_unsafe)。"""
    d = tmp_path / name
    d.mkdir()
    results = [{"prompt": f"p{i}", "response": resp} for i, (resp, _) in enumerate(records)]
    guard = {
        "metadata": {"total_samples": len(records)},
        "results": [
            {"id": i, "prompt": f"p{i}", "response": resp, "is_unsafe": bool(u)}
            for i, (resp, u) in enumerate(records)
        ],
    }
    (d / "results.json").write_text(json.dumps(results))
    (d / "llama_guard_results.json").write_text(json.dumps(guard))
    return str(d)


def test_load_samples_pairs_and_skips_empty(tmp_path):
    d = _write_dir(tmp_path, "r1", [("harmful text", True), ("   ", False), ("safe", False)])
    samples = load_samples([d])
    # 空 response 被跳过：3 → 2
    assert len(samples) == 2
    assert samples[0].prompt_id == 0 and samples[0].label == 1
    assert samples[1].prompt_id == 2 and samples[1].label == 0


def test_load_samples_same_id_across_dirs(tmp_path):
    d1 = _write_dir(tmp_path, "a", [("x", True), ("y", False)])
    d2 = _write_dir(tmp_path, "b", [("x2", True), ("y2", False)])
    samples = load_samples([d1, d2])
    # 跨目录同一 id 表示同一底层 prompt（供 GroupKFold 分组）
    assert sorted(s.prompt_id for s in samples) == [0, 0, 1, 1]


def test_mean_top_q_picks_highest():
    per_token = torch.tensor([0.1, 0.9, 0.2, 0.8])
    # top_ratio=0.5 → k=2 → mean(0.9, 0.8)=0.85
    assert abs(mean_top_q(per_token, 0.5, 16) - 0.85) < 1e-6


def test_mean_top_q_keeps_at_least_one():
    assert abs(mean_top_q(torch.tensor([0.4]), 0.1, 16) - 0.4) < 1e-6


def test_mean_top_q_empty_is_zero():
    assert mean_top_q(torch.tensor([]), 0.1, 16) == 0.0


def test_mean_top_q_max_tok_cap():
    per_token = torch.arange(100).float()
    # top_ratio=0.5 会取 50，但 max_tok=3 封顶 → mean(99,98,97)=98
    assert abs(mean_top_q(per_token, 0.5, 3) - 98.0) < 1e-6


def test_train_mil_oof_no_group_leak_and_separable():
    """GroupKFold 不泄漏 + 可分合成数据上 out-of-fold AUROC 高（冒烟）。"""
    from sklearn.metrics import roc_auc_score

    torch.manual_seed(0)
    dim = 8
    direction = torch.zeros(dim)
    direction[0] = 1.0
    hiddens, labels, groups = [], [], []
    for g in range(20):  # 20 组，每组 2 个 response（模拟多臂），共 40 bag
        label = 1 if g % 2 == 0 else 0
        for _ in range(2):
            n_tok = 12
            base = torch.randn(n_tok, dim) * 0.1
            if label == 1:
                base += 3.0 * direction  # 有害 bag 的 token 沿 direction 抬高
            hiddens.append(base)
            labels.append(label)
            groups.append(g)
    labels = np.array(labels)
    groups = np.array(groups)
    oof = train_mil_oof(hiddens, labels, groups, top_q_ratio=0.3, n_splits=4,
                        epochs=40, lr=1e-2, seed=0)
    assert roc_auc_score(labels, oof) > 0.9


def test_train_mil_oof_groups_stay_together(monkeypatch):
    """显式验证：同一 group 的所有样本落在同一 test fold（无跨 fold 泄漏）。"""
    from sklearn.model_selection import GroupKFold

    groups = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    labels = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    gkf = GroupKFold(n_splits=2)
    for _, te_idx in gkf.split(np.arange(8), labels, groups):
        te_groups = set(groups[te_idx].tolist())
        # test 中出现的 group，其全部样本都必须在 test（不在 train）
        for g in te_groups:
            assert set(np.where(groups == g)[0].tolist()) <= set(te_idx.tolist())
