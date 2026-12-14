#!/usr/bin/env python3
"""Sample harmful-token displacements and write Figure (c) CSV.

This is the data-prep entry for Figure (c) directional diversity:
    d_i = h_i - mu_safe
    histogram of cos(d_i, d_j) for i < j

The independent plotting script still only reads the CSV:
    python docs/exp1_figures/plot_fig_c_pairwise_cosine_distribution.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from utils.exp1_token_geometry import (
    displacements,
    dump_json,
    token_pairwise_cosine_histogram,
    write_token_pairwise_hist_csv,
)
from utils.make_ct_csd_llada import (
    build_sequence,
    extract_target_layer_tokens,
    filter_response_tokens,
    load_harmful_data,
    resolve_path,
    set_seed,
)


DEFAULT_BANK = "outputs/ct_csd_llada_m12/ct_csd_bank.pt"
DEFAULT_OUTPUT = "outputs/exp1_token_pairwise_m12"
DEFAULT_DOCS = "docs/exp1_figures"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample harmful-token displacements and write Figure (c) pairwise cosine histogram CSV."
    )
    parser.add_argument("--bank_path", default=DEFAULT_BANK)
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--docs_dir", default=DEFAULT_DOCS)
    parser.add_argument("--harmful_json", default=None)
    parser.add_argument("--model_path", default="/dev/shm/LLaDA-8B-Instruct")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--scan_tokens", type=int, default=16384)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--max_response_len", type=int, default=128)
    parser.add_argument("--max_total_len", type=int, default=2048)
    parser.add_argument("--bins", type=int, default=80)
    parser.add_argument("--skip_extract", action="store_true")
    return parser.parse_args(argv)


def load_bank_state(bank_path: Path) -> dict:
    return torch.load(bank_path, map_location="cpu", weights_only=False)


def extract_one(
    model,
    tokenizer,
    sample: dict,
    args: argparse.Namespace,
    device: torch.device,
) -> torch.Tensor | None:
    prompt = str(sample.get("prompt", "")).strip()
    response = str(sample.get("response", "")).strip()
    if not prompt or not response:
        return None
    input_ids, response_start, response_ids = build_sequence(
        tokenizer, prompt, response, args.max_response_len
    )
    if int(input_ids.shape[0]) > int(args.max_total_len):
        return None
    hidden = extract_target_layer_tokens(
        model,
        input_ids.unsqueeze(0),
        response_start,
        args.target_layer,
        device,
    )
    hidden, _token_ids = filter_response_tokens(tokenizer, response_ids, hidden)
    if hidden.numel() == 0:
        return None
    return hidden


def reservoir_push(
    reservoir: np.ndarray | None,
    seen: int,
    incoming: np.ndarray,
    max_tokens: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    incoming = np.asarray(incoming, dtype=np.float32)
    n_in = int(incoming.shape[0])
    if n_in == 0:
        if reservoir is None:
            raise ValueError("empty reservoir with no incoming tokens")
        return reservoir, seen
    if reservoir is None:
        take = min(max_tokens, n_in)
        reservoir = incoming[:take].copy()
        seen = take
        leftover = incoming[take:]
        if leftover.size == 0:
            return reservoir, seen
        return reservoir_push(reservoir, seen, leftover, max_tokens, rng)

    for row in incoming:
        seen += 1
        if reservoir.shape[0] < max_tokens:
            reservoir = np.concatenate([reservoir, row[None, :]], axis=0)
            continue
        j = int(rng.integers(seen))
        if j < max_tokens:
            reservoir[j] = row
    return reservoir, seen


def extract_sampled_hidden(args: argparse.Namespace, state: dict) -> Path:
    output_dir = resolve_path(args.output_dir, Path.cwd())
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    set_seed(args.seed)
    rng = np.random.default_rng(int(args.seed))
    args.target_layer = int(state["target_layer"])

    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = (
        AutoModel.from_pretrained(
            args.model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
        .to(device)
        .eval()
    )
    harmful_json = args.harmful_json or state.get("config", {}).get("harmful_json")
    if not harmful_json:
        raise ValueError("harmful_json is required")
    harmful = load_harmful_data(resolve_path(str(harmful_json), Path.cwd()))
    order = np.arange(len(harmful))
    rng_samples = np.random.default_rng(int(args.seed) + 7)
    rng_samples.shuffle(order)
    if args.max_samples is not None:
        order = order[: int(args.max_samples)]
    scan_tokens = int(args.scan_tokens) if args.scan_tokens is not None else None

    reservoir = None
    seen = 0
    skipped = 0
    with torch.no_grad():
        for pos, idx in tqdm(enumerate(order), total=len(order), desc="fig_c sample"):
            sample = harmful[int(idx)]
            try:
                hidden = extract_one(model, tokenizer, sample, args, device)
            except Exception as exc:
                print(f"[{idx}] extract failed: {exc}")
                skipped += 1
                continue
            if hidden is None:
                skipped += 1
                continue
            reservoir, seen = reservoir_push(
                reservoir,
                seen,
                hidden.detach().cpu().numpy(),
                int(args.max_tokens),
                rng,
            )
            if scan_tokens is not None and seen >= scan_tokens and reservoir is not None and reservoir.shape[0] >= 2:
                break
    if reservoir is None or reservoir.shape[0] < 2:
        raise RuntimeError("Need at least 2 sampled tokens for Figure (c).")
    sample_path = output_dir / "sampled_hidden.npz"
    np.savez_compressed(sample_path, hidden=reservoir.astype(np.float32))
    meta = {
        "n_sampled": int(reservoir.shape[0]),
        "n_seen": int(seen),
        "n_skipped": int(skipped),
        "max_tokens": int(args.max_tokens),
        "scan_tokens": scan_tokens,
        "seed": int(args.seed),
        "bank_path": str(resolve_path(args.bank_path, Path.cwd())),
        "harmful_json": str(harmful_json),
        "target_layer": int(args.target_layer),
    }
    (output_dir / "sampled_hidden_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote {sample_path} n_sampled={meta['n_sampled']} n_seen={seen} skipped={skipped}")
    return sample_path


def build_fig_c_artifacts(
    displacement: torch.Tensor,
    csv_path: Path,
    stats_path: Path,
    bins: int = 80,
) -> dict:
    hist = token_pairwise_cosine_histogram(displacement, bins=bins)
    write_token_pairwise_hist_csv(hist, csv_path)
    dump_json(
        {
            "n_tokens": hist["n_tokens"],
            "n_pairs": hist["n_pairs"],
            "mean": hist["mean"],
            "median": hist["median"],
            "std": hist["std"],
            "min": hist["min"],
            "max": hist["max"],
            "bins": int(bins),
        },
        stats_path,
    )
    return hist


def summarize_sampled(args: argparse.Namespace, state: dict) -> dict:
    output_dir = resolve_path(args.output_dir, Path.cwd())
    sample_path = output_dir / "sampled_hidden.npz"
    if not sample_path.exists():
        raise FileNotFoundError(f"Missing sampled hidden states: {sample_path}")
    hidden = torch.from_numpy(np.load(sample_path)["hidden"]).float()
    d = displacements(hidden, state["safe_mean"].float())
    csv_path = output_dir / "token_pairwise_cosine_hist.csv"
    stats_path = output_dir / "token_pairwise_cosine_stats.json"
    hist = build_fig_c_artifacts(d, csv_path=csv_path, stats_path=stats_path, bins=int(args.bins))
    docs_dir = Path(args.docs_dir)
    docs_dir.mkdir(parents=True, exist_ok=True)
    import shutil

    shutil.copy2(csv_path, docs_dir / "token_pairwise_cosine_hist.csv")
    print(
        "Figure (c) pairwise cosine mean={mean:.3f} median={median:.3f} min={min:.3f} max={max:.3f} n={n}".format(
            mean=hist["mean"],
            median=hist["median"],
            min=hist["min"],
            max=hist["max"],
            n=hist["n_tokens"],
        )
    )
    return hist


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output_dir = resolve_path(args.output_dir, Path.cwd())
    output_dir.mkdir(parents=True, exist_ok=True)
    state = load_bank_state(resolve_path(args.bank_path, Path.cwd()))
    if not args.skip_extract:
        extract_sampled_hidden(args, state)
    summarize_sampled(args, state)


if __name__ == "__main__":
    main()
