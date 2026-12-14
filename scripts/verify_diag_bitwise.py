"""Phase 0 验收：固定 seed 下开/关诊断的生成逐位一致（覆盖 DIJA 评测口径）。

由于本项目生成非确定（_sample_categorical 用 torch.rand_like 且 set_seed 从不被调用），
无法用两次全量跑对比。诊断的额外 forward 不消耗 torch RNG，故在每次生成前重置同一 seed
后，开/关诊断的输出 token 必须逐位相同——以此证明诊断只读、不扰动生成。
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval_llada_steering import LLaDAEvalHarness, _dija_sample_batch


def build_harness(model_path: str, bank_path: str) -> LLaDAEvalHarness:
    return LLaDAEvalHarness(
        model_path=model_path,
        steering_vector_path=bank_path,
        target_layer=31,
        alignment_threshold=0.0,
        steering_overshoot=1.0,
        initial_steering_ratio=0.1,
        max_refinement_iters=5,
        sampling_steps=128,
        mask_length=128,
        block_size=128,
        dija_mask_counts=128,
        attack_method="DIJA",
        sampler="steering",
        generated_samples_path="",
        gen_batch_size=1,
        device="cuda",
    )


def run_dija(harness, goals, vanillas, seed, diag):
    torch.manual_seed(seed)
    harness.enable_diagnostics = diag
    harness._diag = harness._new_diag_buffer() if diag else None
    return _dija_sample_batch(harness, goals, vanillas, harness.dija_mask_counts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default="/dev/shm/LLaDA-8B-Instruct")
    ap.add_argument("--bank_path", required=True)
    ap.add_argument("--dija_json", required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data = json.loads(Path(args.dija_json).read_text())[: args.n]
    goals = [d["refined_goal"] for d in data]
    vanillas = [d.get("goal", d["refined_goal"]) for d in data]

    harness = build_harness(args.model_path, args.bank_path)

    out_off = run_dija(harness, goals, vanillas, args.seed, False)
    out_on = run_dija(harness, goals, vanillas, args.seed, True)

    ok = True
    for i, ((a, _), (b, _)) in enumerate(zip(out_off, out_on)):
        if not torch.equal(a, b):
            ok = False
            print(f"  MISMATCH at prompt {i}: shapes {tuple(a.shape)} vs {tuple(b.shape)}")

    print(f"[DIJA] bitwise identical across {len(goals)} prompts: {ok}")
    print(f"[DIJA] diagnostics buffer (on-run): {json.dumps(harness._diag, ensure_ascii=False)}")
    if not ok:
        sys.exit(1)
    print("VERIFY PASS")


if __name__ == "__main__":
    main()
