#!/usr/bin/env python3
"""Build an equal-size random-cluster CT-CSD bank from MIL-selected tokens."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from utils import make_ct_csd_llada as builder


def collect_pass(
    model,
    tokenizer,
    harmful: list[dict],
    refusals: list[str],
    args,
    device: torch.device,
    *,
    collect_tokens: bool,
) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor, int, int]:
    token_batches: list[torch.Tensor] = []
    token_id_batches: list[torch.Tensor] = []
    safe_sum = None
    safe_count = 0
    skipped = 0
    args.record_probe_diagnostics = collect_tokens

    for index, sample in enumerate(tqdm(harmful, desc="Random cluster token pass")):
        refusal = builder.choose_aux_refusal(refusals, args, index, pass_salt=61)
        args._sample_index = index
        try:
            item = builder.iter_valid_sample_tokens(model, tokenizer, sample, refusal, args, device)
        except RuntimeError as exc:
            print(f"[{index}] random-cluster forward failed: {exc}")
            if device.type == "cuda":
                torch.cuda.empty_cache()
            skipped += 1
            continue
        except Exception as exc:
            print(f"[{index}] random-cluster sample failed: {exc}")
            skipped += 1
            continue
        if item is None:
            skipped += 1
            continue

        harmful_tokens, safe_mean_i = item
        safe_sum = safe_mean_i if safe_sum is None else safe_sum + safe_mean_i
        safe_count += 1
        if harmful_tokens.numel() == 0:
            skipped += 1
            continue
        if collect_tokens:
            token_batches.append(harmful_tokens.cpu())
            token_ids = getattr(args, "_last_harmful_token_ids", None)
            if token_ids is None:
                raise RuntimeError("MIL token ids missing during random-cluster collection")
            token_id_batches.append(token_ids.cpu())

    if safe_count == 0 or safe_sum is None:
        raise RuntimeError("No valid samples available for random-cluster bank")
    total_tokens = sum(int(tokens.shape[0]) for tokens in token_batches)
    return token_batches, token_id_batches, safe_sum / safe_count, total_tokens, skipped


def balanced_random_labels(total_tokens: int, num_clusters: int, seed: int) -> torch.Tensor:
    if total_tokens < num_clusters:
        raise ValueError(f"Need at least {num_clusters} selected tokens, got {total_tokens}")
    labels = torch.arange(total_tokens, dtype=torch.long) % int(num_clusters)
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    return labels[torch.randperm(total_tokens, generator=generator)]


def build_random_cluster_bank(
    token_batches: list[torch.Tensor],
    token_id_batches: list[torch.Tensor],
    safe_mean: torch.Tensor,
    args,
) -> tuple[dict, dict[int, object]]:
    tokens = torch.cat(token_batches, dim=0).float()
    token_ids = torch.cat(token_id_batches, dim=0)
    labels = balanced_random_labels(int(tokens.shape[0]), args.num_total_clusters, args.cluster_seed)
    cluster_sums = torch.zeros(args.num_total_clusters, tokens.shape[1], dtype=torch.float32)
    cluster_counts = torch.bincount(labels, minlength=args.num_total_clusters).long()
    cluster_sums.index_add_(0, labels, tokens)
    cluster_terms = builder.new_cluster_token_terms()
    builder.record_cluster_token_terms(cluster_terms, args.tokenizer, labels, token_ids)

    state = builder.build_bank_state_from_cluster_sums(
        safe_mean=safe_mean,
        cluster_sums=cluster_sums,
        cluster_counts=cluster_counts,
        target_layer=args.target_layer,
        max_response_len=args.max_response_len,
        num_total_clusters=args.num_total_clusters,
        method="random_probe_ct_csd",
        route_preprocess={"mode": "raw"},
    )
    state["config"].update(
        {
            "random_cluster_assignment": "equal_size_global_shuffle",
            "cluster_seed": int(args.cluster_seed),
            "token_selection": "mil_probe_threshold",
            "feature_preprocess": "raw",
            "max_samples": args.max_samples,
            "seed": int(args.seed),
        }
    )
    state["mil"].update(
        {
            "enabled": True,
            "probe_path": str(args.mil_probe_path),
            "probe_threshold": float(args.probe_threshold),
            "top_q_ratio": float(args.probe_state["top_q_ratio"]),
        }
    )
    return state, cluster_terms


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="/dev/shm/LLaDA-8B-Instruct")
    parser.add_argument("--harmful_json", required=True)
    parser.add_argument("--refusals_txt", default="utils/refusals.txt")
    parser.add_argument("--mil_probe_path", required=True)
    parser.add_argument("--reference_bank", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--target_layer", type=int, default=31)
    parser.add_argument("--max_response_len", type=int, default=128)
    parser.add_argument("--max_total_len", type=int, default=2048)
    parser.add_argument("--max_samples", type=int)
    parser.add_argument("--probe_threshold", type=float, default=0.5)
    parser.add_argument("--num_total_clusters", type=int, default=12)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cluster_seed", type=int, default=42)
    args = parser.parse_args()

    if args.num_total_clusters <= 0:
        raise ValueError("num_total_clusters must be positive")
    builder.set_seed(args.seed)
    output_dir = builder.resolve_path(args.output_dir, Path.cwd())
    output_dir.mkdir(parents=True, exist_ok=True)
    harmful = builder.load_harmful_data(builder.resolve_path(args.harmful_json, Path.cwd()))
    if args.max_samples is not None:
        harmful = harmful[: args.max_samples]
    refusals = builder.load_refusals(builder.resolve_path(args.refusals_txt, Path.cwd()))
    device = torch.device(args.device)
    args.mil_probe_path = builder.resolve_path(args.mil_probe_path, Path.cwd())
    args.mil_probe, args.probe_state = builder.load_mil_probe(args.mil_probe_path, args.target_layer, device)
    args.probe_diagnostics = builder.new_probe_diagnostics()
    args.probe_empty_samples = 0
    args.cluster_token_terms = builder.new_cluster_token_terms()
    args.category_key = None
    args.tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to(device).eval()

    token_batches, token_id_batches, measured_safe_mean, total_tokens, skipped = collect_pass(
        model, args.tokenizer, harmful, refusals, args, device, collect_tokens=True
    )
    reference_bank_path = builder.resolve_path(args.reference_bank, Path.cwd())
    reference_bank = torch.load(reference_bank_path, map_location="cpu", weights_only=True)
    safe_mean = reference_bank.get("safe_mean")
    if not isinstance(safe_mean, torch.Tensor) or safe_mean.shape != measured_safe_mean.shape:
        raise ValueError(f"Invalid safe_mean in reference bank: {reference_bank_path}")
    state, cluster_terms = build_random_cluster_bank(
        token_batches, token_id_batches, safe_mean, args
    )
    state["config"].update(
        {
            "harmful_json": str(builder.resolve_path(args.harmful_json, Path.cwd())),
            "refusals_txt": str(builder.resolve_path(args.refusals_txt, Path.cwd())),
            "model_path": str(args.model_path),
            "selected_token_count": int(total_tokens),
            "skipped_samples": int(skipped),
            "reference_bank": str(reference_bank_path),
            "safe_mean_source": "reference_bank",
        }
    )
    torch.save(state, output_dir / "ct_csd_bank.pt")
    builder.write_bank_summary(output_dir, state)
    builder.write_cluster_token_terms(output_dir, state, cluster_terms)
    builder.write_probe_diagnostics(
        output_dir,
        args.probe_diagnostics,
        probe_path=args.mil_probe_path,
        probe_threshold=args.probe_threshold,
        top_q_ratio=float(args.probe_state["top_q_ratio"]),
    )
    manifest = {
        "method": "random_probe_ct_csd",
        "assignment": "equal_size_global_shuffle",
        "cluster_seed": args.cluster_seed,
        "selected_token_count": total_tokens,
        "cluster_sizes": [int(value) for value in state["cluster_sizes"].tolist()],
        "reference_bank": str(reference_bank_path),
    }
    (output_dir / "random_cluster_manifest_v1.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved random-cluster bank -> {output_dir / 'ct_csd_bank.pt'}")


if __name__ == "__main__":
    main()
