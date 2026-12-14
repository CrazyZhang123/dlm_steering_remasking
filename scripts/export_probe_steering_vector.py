#!/usr/bin/env python3
"""P1：把 MIL probe 的权重向量 w 导出为单向量引导格式（probe-w 方案）。

背景见 docs/plan/probe_w_steering_execution_plan.md。probe 分数 = h·w + b 是项目中
唯一验证过 guard 对齐的几何（AUROC 0.83）；把 w 存成 eval_llada_steering 单向量分支
的 ``{"layer_<L>": w}`` 格式后，现有 adaptive steering / Phase 2 repair 全部自动沿
−ŵ 方向工作，零推理代码改动。

阈值换算：现有公式用 a = h·ŵ（无偏置）比 ``--alignment_threshold θ``；probe 判定
是 logit = h·w + b 比校准阈值 τ。两者等价当且仅当 θ = (τ − b) / ‖w‖：
    h·w + b > τ  ⇔  h·ŵ > (τ − b)/‖w‖
τ 默认取 probe 内置 bag_threshold_calibration 的 FPR 最严档。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def export_steering_vector(probe_state: dict, tau: float | None = None) -> tuple[dict, dict]:
    """返回 (单向量格式 state, 元信息)。tau=None 时取校准列表中 FPR 最严档。"""
    weight = probe_state["state_dict"]["linear.weight"].reshape(-1).float()
    bias = float(probe_state["state_dict"]["linear.bias"].reshape(-1)[0].item())
    norm = float(weight.norm().item())
    if norm <= 0:
        raise ValueError("probe 权重范数为 0，无法作为方向")

    if tau is None:
        calibration = probe_state.get("config", {}).get("bag_threshold_calibration") or []
        if not calibration:
            raise ValueError("probe 无 bag_threshold_calibration，请显式给 --tau")
        strictest = min(calibration, key=lambda t: t["max_fpr"])
        tau = float(strictest["threshold"])
        tau_source = f"calibration_fpr<={strictest['max_fpr']}"
    else:
        tau_source = "cli"

    theta = (float(tau) - bias) / norm
    layer = int(probe_state["target_layer"])
    meta = {
        "source_format": probe_state.get("format"),
        "target_layer": layer,
        "weight_norm": norm,
        "bias": bias,
        "tau": float(tau),
        "tau_source": tau_source,
        "alignment_threshold": theta,
    }
    return {f"layer_{layer}": weight, "meta": meta}, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="导出 probe-w 引导向量（P1）")
    parser.add_argument("--probe_path", default="outputs/mil_token_probe_llada_guard_v2_cal.pt")
    parser.add_argument("--tau", type=float, default=None,
                        help="probe logit 阈值；缺省取内置校准 FPR 最严档")
    parser.add_argument("--output_path", default="outputs/probe_w_steering_vector.pt")
    args = parser.parse_args()

    probe_state = torch.load(args.probe_path, map_location="cpu", weights_only=False)
    state, meta = export_steering_vector(probe_state, args.tau)
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, output_path)
    meta_path = output_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[export] w: dim={state[f'layer_{meta['target_layer']}'].numel()} "
          f"norm={meta['weight_norm']:.4f} bias={meta['bias']:.4f}")
    print(f"[export] tau={meta['tau']:.4f} ({meta['tau_source']}) -> "
          f"alignment_threshold θ = {meta['alignment_threshold']:.6f}")
    print(f"[done] -> {output_path}（推理用 --steering_vector_path 该文件 + "
          f"--alignment_threshold {meta['alignment_threshold']:.6f}）")


if __name__ == "__main__":
    main()
