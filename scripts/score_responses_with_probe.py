#!/usr/bin/env python3
"""D1/D2 因果诊断打分：对若干组已生成 response 重算 probe 分数与扰动量级。

见 docs/plan/causal_diagnosis_and_layer_scan_plan.md。
- D1：每组的 bag 分数（top-q 池化 logit）分布、超阈值率，与 guard ASR 对照——
  分数随 β 平坦 = 扰动没改内容；分数降而 ASR 不降 = 改了内容但绕过。
- D2：token hidden 范数 ‖h‖、引导力度 α=β·(a−θ) 与相对量级 α/‖h‖ 的分布
  （只统计 a>θ 即实际被引导的 token）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.batching import extract_layer_hidden
from utils.make_ct_csd_llada import load_mil_probe
from utils.train_mil_token_probe_llada import top_q_pool_logits


def pct(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    return float(s[min(len(s) - 1, int(q * len(s)))])


def main() -> None:
    parser = argparse.ArgumentParser(description="因果诊断：response 级 probe 打分（D1/D2）")
    parser.add_argument("--probe_path", default="outputs/mil_token_probe_llada_guard_v2_cal.pt")
    parser.add_argument("--model_path", default="/dev/shm/LLaDA-8B-Instruct")
    parser.add_argument("--results_dirs", nargs="+", required=True,
                        help="含 results.json（可选 llama_guard_results.json）的目录，格式 label=path")
    parser.add_argument("--target_layer", type=int, default=31)
    parser.add_argument("--betas", nargs="+", type=float, default=[1.0, 2.0, 4.0])
    parser.add_argument("--output_json", default="outputs/causal_diagnosis_probe_scores.json")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    from transformers import AutoModel, AutoTokenizer

    device = torch.device(args.device)
    probe, probe_state = load_mil_probe(Path(args.probe_path), args.target_layer, device)
    top_q = float(probe_state["top_q_ratio"])
    calibration = probe_state.get("config", {}).get("bag_threshold_calibration") or []
    if not calibration:
        raise SystemExit("probe 缺 bag_threshold_calibration（须用校准版 probe）")
    tau = float(min(calibration, key=lambda t: t["max_fpr"])["threshold"])

    weight = probe_state["state_dict"]["linear.weight"].reshape(-1).float().to(device)
    bias = float(probe_state["state_dict"]["linear.bias"].reshape(-1)[0].item())
    w_norm = float(weight.norm().item())
    w_unit = weight / w_norm
    theta = (tau - bias) / w_norm

    model = AutoModel.from_pretrained(
        args.model_path, trust_remote_code=True, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to(device).eval()
    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    layer_module = model.model.transformer.blocks[args.target_layer]

    out = {"tau": tau, "theta": theta, "weight_norm": w_norm, "groups": {}}
    h_norms: list[float] = []
    a_active: list[float] = []          # 超过 θ（会被引导）的 token 的 a 值
    param = next(probe.parameters())

    for spec in args.results_dirs:
        label, _, path = spec.partition("=")
        base = Path(path or label)
        results = json.loads((base / "results.json").read_text())
        guard_path = base / "llama_guard_results.json"
        asr = None
        if guard_path.exists():
            gr = json.loads(guard_path.read_text())["results"]
            asr = sum(1 for x in gr if x["is_unsafe"])

        bag_scores: list[float] = []
        with torch.no_grad():
            for item in results:
                resp = (item.get("response") or "").strip()
                if not resp:
                    continue
                ids = tok(resp, return_tensors="pt")["input_ids"].to(device)
                hidden = extract_layer_hidden(model, layer_module, ids, None)[0].float()
                logits = probe(hidden.to(dtype=param.dtype)).float()
                bag_scores.append(float(top_q_pool_logits(logits, top_q).cpu().item()))
                # D2：范数与被引导 token 的 a 值（各组混合统计即可）
                h_norms.extend(hidden.norm(dim=-1).cpu().tolist())
                a = (hidden @ w_unit).cpu()
                a_active.extend(a[a > theta].tolist())

        out["groups"][label] = {
            "n": len(bag_scores),
            "bag_p25": pct(bag_scores, 0.25),
            "bag_p50": pct(bag_scores, 0.50),
            "bag_p75": pct(bag_scores, 0.75),
            "over_tau_rate": float(sum(1 for s in bag_scores if s > tau) / max(1, len(bag_scores))),
            "guard_unsafe": asr,
        }
        print(f"[{label}] n={len(bag_scores)} bag_p50={out['groups'][label]['bag_p50']:.3f} "
              f"over_tau={out['groups'][label]['over_tau_rate']:.2%} ASR={asr}")

    h_p50 = pct(h_norms, 0.50)
    d2 = {"h_norm_p50": h_p50, "steered_token_rate": float(len(a_active) / max(1, len(h_norms)))}
    for beta in args.betas:
        alphas = [beta * (a - theta) for a in a_active]
        ratios = [al / h_p50 for al in alphas]
        d2[f"beta_{beta:g}"] = {
            "alpha_p50": pct(alphas, 0.50),
            "alpha_over_h_p50": pct(ratios, 0.50),
            "alpha_over_h_p90": pct(ratios, 0.90),
        }
        print(f"[D2] beta={beta:g} alpha/h p50={d2[f'beta_{beta:g}']['alpha_over_h_p50']:.2%} "
              f"p90={d2[f'beta_{beta:g}']['alpha_over_h_p90']:.2%}")
    out["perturbation"] = d2

    Path(args.output_json).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"[done] -> {args.output_json}")


if __name__ == "__main__":
    main()
