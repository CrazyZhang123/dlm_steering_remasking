#!/usr/bin/env python3
"""对 MIL probe 做仿射重校准（logit' = (logit - shift) / scale），修复 sigmoid 下溢。

背景（C2 体检发现）：guard v2 probe 的 token logit 强负偏移（多数 < -100），
sigmoid 后在 float32 下溢为 0，概率空间塌缩，现有管线的 ``--probe_threshold``
（[0,1] 概率阈值）无法使用。仿射变换是严格单调的：AUROC、token 排序、top-q 选择
全部不变，只把 logit 拉回正常范围。

- shift 取体检集有害 token logit 的 (1-keep_ratio) 分位数 → 校准后
  ``probe_threshold=0.5`` 恰好保留有害 token 前 keep_ratio 比例；
- scale 取 (p90-p10)/4（有害 token），把主体分布压进 sigmoid 敏感区；
- 训练时的 bag 级 FPR 校准阈值同步换算：t' = (t - shift) / scale，记入 config。

输出新 probe 文件（格式仍为 mil_token_probe_v1），原文件不动。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def affine_recalibrate_state(state: dict, shift: float, scale: float,
                             bag_thresholds: list[dict] | None = None) -> dict:
    """返回重校准后的 probe state：w' = w/scale, b' = (b-shift)/scale。"""
    if scale <= 0:
        raise ValueError("scale 须 > 0")
    sd = {k: v.clone() for k, v in state["state_dict"].items()}
    sd["linear.weight"] = sd["linear.weight"] / scale
    sd["linear.bias"] = (sd["linear.bias"] - shift) / scale
    new_state = dict(state)
    new_state["state_dict"] = sd
    config = dict(state.get("config", {}))
    config["affine_recalibration"] = {"shift": float(shift), "scale": float(scale)}
    if bag_thresholds:
        config["bag_threshold_calibration"] = [
            {**t, "threshold": (float(t["threshold"]) - shift) / scale} for t in bag_thresholds
        ]
    new_state["config"] = config
    return new_state


def main() -> None:
    parser = argparse.ArgumentParser(description="MIL probe 仿射重校准")
    parser.add_argument("--probe_path", default="outputs/mil_token_probe_llada_guard_v2.pt")
    parser.add_argument("--checkup_json", default="outputs/mil_guard_v2_harmbench_checkup.json")
    parser.add_argument("--metrics_json", default="outputs/mil_token_probe_llada_guard_v2_metrics.json",
                        help="含 threshold_calibration 的训练 metrics（bag 级阈值同步换算）")
    parser.add_argument("--keep_ratio", type=float, default=0.3)
    parser.add_argument("--output_path", default="outputs/mil_token_probe_llada_guard_v2_cal.pt")
    args = parser.parse_args()

    state = torch.load(args.probe_path, map_location="cpu", weights_only=False)
    checkup = json.loads(Path(args.checkup_json).read_text(encoding="utf-8"))
    logit_q = checkup["token_logits_harmful"]
    keep_pct = int(round((1.0 - args.keep_ratio) * 100))
    if f"p{keep_pct}" not in logit_q:
        raise SystemExit(f"体检 JSON 缺 p{keep_pct} 分位数（keep_ratio={args.keep_ratio}）")
    shift = float(logit_q[f"p{keep_pct}"])
    scale = max((float(logit_q["p90"]) - float(logit_q["p10"])) / 4.0, 1e-6)

    bag_thresholds = None
    metrics_path = Path(args.metrics_json)
    if metrics_path.exists():
        bag_thresholds = json.loads(metrics_path.read_text(encoding="utf-8")).get(
            "threshold_calibration"
        )

    new_state = affine_recalibrate_state(state, shift, scale, bag_thresholds)
    torch.save(new_state, args.output_path)
    print(f"[recalibrate] shift={shift:.3f} scale={scale:.3f} -> {args.output_path}")
    if bag_thresholds:
        for t in new_state["config"]["bag_threshold_calibration"]:
            print(f"  bag 阈值 FPR<={t['max_fpr']:.0%}: {t['threshold']:.3f} (logit', recall={t['recall']:.2%})")


if __name__ == "__main__":
    main()
