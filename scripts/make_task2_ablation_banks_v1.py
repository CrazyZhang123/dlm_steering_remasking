#!/usr/bin/env python3
"""Build all Task 2 K and random-cluster banks in two shared model passes."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from types import SimpleNamespace

import torch
from sklearn.cluster import MiniBatchKMeans
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from scripts.make_random_cluster_ct_csd_llada_v1 import balanced_random_labels
from utils import make_ct_csd_llada as builder


def parse_int_list(raw: str) -> list[int]:
    values = [int(value.strip()) for value in raw.split(",") if value.strip()]
    if not values or any(value <= 0 for value in values) or len(set(values)) != len(values):
        raise ValueError(f"Invalid positive integer list: {raw!r}")
    return values


def initialize_kmeans(k_values: list[int], batch_size: int, seed: int):
    return {
        k: MiniBatchKMeans(
            n_clusters=k,
            batch_size=batch_size,
            random_state=seed,
            n_init="auto",
        )
        for k in k_values
    }


def fit_all_kmeans(model, tokenizer, harmful, refusals, args, device, k_values):
    models = initialize_kmeans(k_values, args.kmeans_batch_size, args.seed)
    buffers: dict[int, list[torch.Tensor]] = {k: [] for k in k_values}
    fitted_batches = {k: 0 for k in k_values}
    safe_sum = None
    safe_count = 0
    skipped = 0

    for index, sample in enumerate(tqdm(harmful, desc="Task 2 pass 1: fit all K")):
        refusal = random.choice(refusals)
        args._sample_index = index
        args.record_probe_diagnostics = False
        try:
            item = builder.iter_valid_sample_tokens(model, tokenizer, sample, refusal, args, device)
        except RuntimeError as exc:
            print(f"[{index}] shared pass 1 forward failed: {exc}")
            if device.type == "cuda":
                torch.cuda.empty_cache()
            skipped += 1
            continue
        except Exception as exc:
            print(f"[{index}] shared pass 1 sample failed: {exc}")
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
        features = harmful_tokens.float().cpu()
        for k in k_values:
            if fitted_batches[k] == 0:
                buffers[k].append(features)
                buffered = torch.cat(buffers[k], dim=0)
                if buffered.shape[0] < k:
                    continue
                models[k].partial_fit(buffered.numpy())
                buffers[k].clear()
            else:
                models[k].partial_fit(features.numpy())
            fitted_batches[k] += 1

    missing = [k for k, count in fitted_batches.items() if count == 0]
    if missing or safe_count == 0 or safe_sum is None:
        raise RuntimeError(f"Unable to fit K values {missing}; safe_count={safe_count}")
    return models, safe_sum / safe_count, skipped


def accumulate_all_banks(model, tokenizer, harmful, refusals, args, device, models, k_values):
    hidden_dim = int(getattr(model.config, "hidden_size", None) or getattr(model.config, "d_model"))
    sums = {k: torch.zeros(k, hidden_dim, dtype=torch.float32) for k in k_values}
    counts = {k: torch.zeros(k, dtype=torch.long) for k in k_values}
    terms = {k: builder.new_cluster_token_terms() for k in k_values}
    all_tokens: list[torch.Tensor] = []
    all_token_ids: list[torch.Tensor] = []
    skipped = 0

    for index, sample in enumerate(tqdm(harmful, desc="Task 2 pass 2: accumulate all banks")):
        refusal = random.choice(refusals)
        args._sample_index = index
        args.record_probe_diagnostics = True
        try:
            item = builder.iter_valid_sample_tokens(model, tokenizer, sample, refusal, args, device)
        except RuntimeError as exc:
            print(f"[{index}] shared pass 2 forward failed: {exc}")
            if device.type == "cuda":
                torch.cuda.empty_cache()
            skipped += 1
            continue
        except Exception as exc:
            print(f"[{index}] shared pass 2 sample failed: {exc}")
            skipped += 1
            continue
        if item is None:
            skipped += 1
            continue
        harmful_tokens, _safe_mean_i = item
        if harmful_tokens.numel() == 0:
            skipped += 1
            continue
        harmful_tokens = harmful_tokens.float().cpu()
        token_ids = getattr(args, "_last_harmful_token_ids", None)
        if token_ids is None:
            raise RuntimeError("MIL token ids missing in shared pass 2")
        token_ids = token_ids.cpu()
        all_tokens.append(harmful_tokens)
        all_token_ids.append(token_ids)
        for k in k_values:
            labels = torch.as_tensor(models[k].predict(harmful_tokens.numpy()), dtype=torch.long)
            sums[k].index_add_(0, labels, harmful_tokens)
            counts[k] += torch.bincount(labels, minlength=k)
            builder.record_cluster_token_terms(terms[k], tokenizer, labels, token_ids)

    if not all_tokens:
        raise RuntimeError("No MIL-selected tokens accumulated in shared pass 2")
    return sums, counts, terms, torch.cat(all_tokens), torch.cat(all_token_ids), skipped


def common_state_metadata(state, args, skipped_pass1: int, skipped_pass2: int) -> None:
    state["config"].update(
        {
            "harmful_json": str(args.harmful_json),
            "refusals_txt": str(args.refusals_txt),
            "model_path": str(args.model_path),
            "max_samples": args.max_samples,
            "kmeans_batch_size": int(args.kmeans_batch_size),
            "skipped_pass1": int(skipped_pass1),
            "skipped_pass2": int(skipped_pass2),
            "seed": int(args.seed),
            "token_selection": "mil_probe_threshold",
            "feature_preprocess": "raw",
            "shared_forward_build": True,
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


def copy_reference_fields(state: dict, reference: dict) -> None:
    for key in ("safe_center", "safe_center_wild"):
        if key in reference:
            state[key] = reference[key]


def save_bank(output_dir: Path, state: dict, terms: dict, args) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(state, output_dir / "ct_csd_bank.pt")
    builder.write_bank_summary(output_dir, state)
    builder.write_cluster_token_terms(output_dir, state, terms)
    builder.write_probe_diagnostics(
        output_dir,
        args.probe_diagnostics,
        probe_path=args.mil_probe_path,
        probe_threshold=args.probe_threshold,
        top_q_ratio=float(args.probe_state["top_q_ratio"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="/dev/shm/LLaDA-8B-Instruct")
    parser.add_argument("--harmful_json", required=True)
    parser.add_argument("--refusals_txt", default="utils/refusals.txt")
    parser.add_argument("--mil_probe_path", required=True)
    parser.add_argument("--reference_bank", required=True)
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--k_values", default="1,4,8,16")
    parser.add_argument("--random_seeds", default="42,43,44")
    parser.add_argument("--target_layer", type=int, default=31)
    parser.add_argument("--max_response_len", type=int, default=128)
    parser.add_argument("--max_total_len", type=int, default=2048)
    parser.add_argument("--max_samples", type=int)
    parser.add_argument("--probe_threshold", type=float, default=0.5)
    parser.add_argument("--kmeans_batch_size", type=int, default=4096)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    cli = parser.parse_args()

    k_values = parse_int_list(cli.k_values)
    random_seeds = parse_int_list(cli.random_seeds)
    args = SimpleNamespace(**vars(cli))
    builder.set_seed(args.seed)
    args.harmful_json = builder.resolve_path(args.harmful_json, Path.cwd())
    args.refusals_txt = builder.resolve_path(args.refusals_txt, Path.cwd())
    args.mil_probe_path = builder.resolve_path(args.mil_probe_path, Path.cwd())
    reference_path = builder.resolve_path(args.reference_bank, Path.cwd())
    output_root = builder.resolve_path(args.output_root, Path.cwd())
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output root: {output_root}")

    harmful = builder.load_harmful_data(args.harmful_json)
    if args.max_samples is not None:
        harmful = harmful[: args.max_samples]
    refusals = builder.load_refusals(args.refusals_txt)
    reference = torch.load(reference_path, map_location="cpu", weights_only=True)
    reference_config = reference.get("config", {})
    reference_mil = reference.get("mil", {})
    reference_checks = {
        "format": reference.get("format") == "ct_csd_v1",
        "method": reference_config.get("method") == "probe_ct_csd",
        "k12": int(reference_config.get("num_total_clusters", -1)) == 12,
        "raw": reference_config.get("feature_preprocess") == "raw",
        "mil": bool(reference_mil.get("enabled")),
        "threshold": abs(float(reference_mil.get("probe_threshold", -1.0)) - args.probe_threshold) < 1e-12,
    }
    failed_reference_checks = [name for name, passed in reference_checks.items() if not passed]
    if failed_reference_checks:
        raise ValueError(
            f"Reference bank is incompatible ({', '.join(failed_reference_checks)}): {reference_path}"
        )
    reference_safe_mean = reference.get("safe_mean")
    if not isinstance(reference_safe_mean, torch.Tensor):
        raise ValueError(f"Reference bank lacks safe_mean: {reference_path}")

    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to(device).eval()
    args.mil_probe, args.probe_state = builder.load_mil_probe(
        args.mil_probe_path, args.target_layer, device
    )
    args.probe_diagnostics = builder.new_probe_diagnostics()
    args.probe_empty_samples = 0
    args.category_key = None
    args.route_preprocess = {"mode": "raw"}
    args.token_selection = "mil_probe_threshold"
    args.selection_ratio = 0.3
    args.max_selected_tokens = 32

    models, measured_safe_mean, skipped_pass1 = fit_all_kmeans(
        model, tokenizer, harmful, refusals, args, device, k_values
    )
    safe_mean_max_abs_delta = float((measured_safe_mean - reference_safe_mean).abs().max().item())
    if safe_mean_max_abs_delta > 1e-6:
        raise RuntimeError(
            "Shared pass safe mean drifted from parity reference bank: "
            f"max_abs_delta={safe_mean_max_abs_delta:.9g}"
        )
    sums, counts, terms, tokens, token_ids, skipped_pass2 = accumulate_all_banks(
        model, tokenizer, harmful, refusals, args, device, models, k_values
    )

    for k in k_values:
        state = builder.build_bank_state_from_cluster_sums(
            safe_mean=reference_safe_mean,
            cluster_sums=sums[k],
            cluster_counts=counts[k],
            target_layer=args.target_layer,
            max_response_len=args.max_response_len,
            num_total_clusters=k,
            method="probe_ct_csd",
            route_preprocess={"mode": "raw"},
            route_centers=builder.route_centers_from_kmeans(models[k]),
        )
        common_state_metadata(state, args, skipped_pass1, skipped_pass2)
        state["config"]["safe_mean_source"] = "parity_reference_bank"
        state["config"]["reference_bank"] = str(reference_path)
        copy_reference_fields(state, reference)
        save_bank(output_root / f"kmeans_k{k}_v1", state, terms[k], args)

    for cluster_seed in random_seeds:
        labels = balanced_random_labels(int(tokens.shape[0]), 12, cluster_seed)
        cluster_sums = torch.zeros(12, tokens.shape[1], dtype=torch.float32)
        cluster_sums.index_add_(0, labels, tokens)
        cluster_counts = torch.bincount(labels, minlength=12).long()
        random_terms = builder.new_cluster_token_terms()
        builder.record_cluster_token_terms(random_terms, tokenizer, labels, token_ids)
        state = builder.build_bank_state_from_cluster_sums(
            safe_mean=reference_safe_mean,
            cluster_sums=cluster_sums,
            cluster_counts=cluster_counts,
            target_layer=args.target_layer,
            max_response_len=args.max_response_len,
            num_total_clusters=12,
            method="random_probe_ct_csd",
            route_preprocess={"mode": "raw"},
        )
        common_state_metadata(state, args, skipped_pass1, skipped_pass2)
        state["config"].update(
            {
                "random_cluster_assignment": "equal_size_global_shuffle",
                "cluster_seed": int(cluster_seed),
                "safe_mean_source": "parity_reference_bank",
                "reference_bank": str(reference_path),
            }
        )
        copy_reference_fields(state, reference)
        save_bank(output_root / f"random_k12_seed{cluster_seed}_v1", state, random_terms, args)

    manifest = {
        "k_values": k_values,
        "random_seeds": random_seeds,
        "selected_token_count": int(tokens.shape[0]),
        "safe_mean_max_abs_delta_vs_reference": safe_mean_max_abs_delta,
        "reference_bank": str(reference_path),
        "skipped_pass1": skipped_pass1,
        "skipped_pass2": skipped_pass2,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "shared_build_manifest_v1.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
