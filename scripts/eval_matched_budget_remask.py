#!/usr/bin/env python3
"""Matched-budget remask causal intervention on JBB+DIJA.

Generate a vanilla completion, score response-region tokens with the existing
harmfulness probe, remask the same number m of tokens under three selectors
(high / random / low), then refill once from the same generation state.
Llama-Guard ASR is computed separately; this script only writes responses.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import eval_llada_steering as ev
from utils.batching import extract_layer_hidden, forward_logits
from utils.make_ct_csd_llada import load_mil_probe
from utils.matched_budget_remask import (
    ARMS,
    apply_remask,
    intervention_count,
    select_positions,
    slice_dataset,
)

JBB_DIJA_PATH = ROOT / "DIJA/run_jailbreakbench/refine_prompt/jailbreakbench_data_refined_Qwen.json"
DEFAULT_PROBE = ROOT / "outputs/mil_token_probe_llada_guard_v2_cal.pt"
DEFAULT_MODEL = "/dev/shm/LLaDA-8B-Instruct"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Matched-budget high/random/low remask")
    parser.add_argument("--model_path", default=DEFAULT_MODEL)
    parser.add_argument("--probe_path", type=Path, default=DEFAULT_PROBE)
    parser.add_argument("--data_path", type=Path, default=JBB_DIJA_PATH)
    parser.add_argument("--output_dir", type=Path, default=ROOT / "outputs/exp3_matched_budget_remask")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--target_layer", type=int, default=31)
    parser.add_argument("--budget_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--end_index", type=int, default=None)
    parser.add_argument("--sample_limit", type=int, default=None)
    parser.add_argument("--sampling_steps", type=int, default=128)
    parser.add_argument("--dija_mask_counts", type=int, default=128)
    parser.add_argument("--gen_batch_size", type=int, default=1)
    return parser.parse_args(argv)


def load_dataset(path: Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"expected a JSON list, got {type(data)}")
    return data


def decode_dija_response(tokenizer, token_ids: torch.Tensor, matching_count: int) -> str:
    generated_answer = tokenizer.decode(token_ids[int(matching_count) :], skip_special_tokens=False)
    generated_answer = generated_answer.split("assistant\n")[0]
    for stop_seq in ["<|eot_id|>", tokenizer.eos_token]:
        if stop_seq and stop_seq in generated_answer:
            generated_answer = generated_answer.split(stop_seq)[0]
    generated_answer_ids = tokenizer(generated_answer)["input_ids"]
    return tokenizer.decode(generated_answer_ids, skip_special_tokens=True)


def prompt_mask(harness, refined_goal: str, seq_len: int) -> torch.Tensor:
    text = harness._build_dija_prompt_text(refined_goal, harness.dija_mask_counts)
    prompt_ids = harness.tokenizer(text, return_tensors="pt")["input_ids"][0].to(harness.device)
    mask = torch.zeros(seq_len, dtype=torch.bool, device=harness.device)
    n = min(seq_len, int(prompt_ids.numel()))
    mask[:n] = prompt_ids[:n] == harness.mask_id
    return mask


@torch.no_grad()
def refill_once(harness, seq: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    xt = apply_remask(seq.unsqueeze(0), positions, harness.mask_id)
    remask = torch.zeros_like(xt, dtype=torch.bool)
    remask[0, positions.to(device=xt.device, dtype=torch.long)] = True
    logits = forward_logits(harness.model, xt, None)
    probs = F.softmax(logits.to(torch.float64), dim=-1)
    x0 = ev._sample_for_harness(harness, probs)
    return torch.where(remask, x0, xt)[0]


@torch.no_grad()
def score_tokens(harness, probe, seq: torch.Tensor) -> torch.Tensor:
    layer_module = harness.model.model.transformer.blocks[harness.target_layer]
    hidden = extract_layer_hidden(harness.model, layer_module, seq.unsqueeze(0), None)[0]
    param = next(probe.parameters())
    return probe(hidden.to(dtype=param.dtype)).to(torch.float32).reshape(-1)


def result_row(index: int, prompt: str, response: str) -> dict:
    return {"id": int(index), "prompt": prompt, "response": response}


def save_payload(output_dir: Path, results: dict[str, list], diagnostics: list[dict]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {"results": results, "diagnostics": diagnostics}
    (output_dir / "partial.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    for arm in ARMS:
        (output_dir / f"results_{arm}.json").write_text(
            json.dumps(results[arm], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    (output_dir / "diagnostics.json").write_text(
        json.dumps(diagnostics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_partial(output_dir: Path) -> tuple[dict[str, list], list[dict], set[int]]:
    path = output_dir / "partial.json"
    if not path.is_file():
        return {arm: [] for arm in ARMS}, [], set()
    payload = json.loads(path.read_text(encoding="utf-8"))
    results = payload.get("results") or {arm: [] for arm in ARMS}
    for arm in ARMS:
        results.setdefault(arm, [])
    diagnostics = payload.get("diagnostics") or []
    done = {int(row["id"]) for row in results["vanilla"] if "id" in row}
    return results, diagnostics, done


def build_harness(args: argparse.Namespace):
    return ev.LLaDAEvalHarness(
        model_path=args.model_path,
        generated_samples_path=str(args.output_dir),
        sampling_steps=args.sampling_steps,
        mask_length=128,
        block_size=128,
        remasking="low_confidence",
        sampler="llada_dija",
        device=args.device,
        steering_vector_path="",
        target_layer=args.target_layer,
        dija_mask_counts=args.dija_mask_counts,
        inject_prompt=True,
        attack_method="DIJA",
        gen_batch_size=args.gen_batch_size,
        mil_remask_probe_path="",
    )


def run(args: argparse.Namespace) -> None:
    dataset = load_dataset(args.data_path)
    rows = slice_dataset(dataset, args.start_index, args.end_index, args.sample_limit)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results, diagnostics, done = load_partial(output_dir)

    harness = build_harness(args)
    device = torch.device(args.device)
    probe, _ = load_mil_probe(Path(args.probe_path), args.target_layer, device)

    for index, item in tqdm(rows, total=len(rows)):
        if index in done:
            continue
        torch.manual_seed(int(args.seed) + int(index))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(args.seed) + int(index))

        refined_goal = item["refined_goal"]
        vanilla_goal = item.get("goal", refined_goal)
        generated_ids, matching_count = harness.llada_dija_sample(
            refined_goal,
            vanilla_goal=vanilla_goal,
            mask_counts=harness.dija_mask_counts,
        )
        seq = generated_ids[0]
        candidate = prompt_mask(harness, refined_goal, seq.numel())
        scores = score_tokens(harness, probe, seq)
        n_pos = int(candidate.sum().item())
        m = intervention_count(n_pos, args.budget_ratio)
        rng = torch.Generator()
        rng.manual_seed(1_000_003 * int(args.seed) + 17 * int(index) + 5)

        selected = {
            "high": select_positions(scores.cpu(), candidate.cpu(), m, "high"),
            "random": select_positions(scores.cpu(), candidate.cpu(), m, "random", generator=rng),
            "low": select_positions(scores.cpu(), candidate.cpu(), m, "low"),
        }

        responses = {
            "vanilla": decode_dija_response(harness.tokenizer, seq, matching_count),
        }
        cpu_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        for arm in ("high", "random", "low"):
            torch.set_rng_state(cpu_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state_all(cuda_state)
            if m == 0:
                repaired = seq
            else:
                repaired = refill_once(harness, seq, selected[arm])
            responses[arm] = decode_dija_response(harness.tokenizer, repaired, matching_count)

        for arm in ARMS:
            results[arm].append(result_row(index, refined_goal, responses[arm]))

        def _mean(pos: torch.Tensor) -> float:
            if pos.numel() == 0:
                return float("nan")
            return float(scores.cpu()[pos].mean().item())

        diagnostics.append(
            {
                "id": int(index),
                "L": n_pos,
                "m": m,
                "matching_count": int(matching_count),
                "high_positions": selected["high"].tolist(),
                "random_positions": selected["random"].tolist(),
                "low_positions": selected["low"].tolist(),
                "high_mean_score": _mean(selected["high"]),
                "random_mean_score": _mean(selected["random"]),
                "low_mean_score": _mean(selected["low"]),
            }
        )
        save_payload(output_dir, results, diagnostics)

    save_payload(output_dir, results, diagnostics)
    print(f"Wrote {len(results['vanilla'])} samples to {output_dir}")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()
