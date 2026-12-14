#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from tqdm import tqdm

from utils.ct_csd_bank import CTCSDBank
from utils.exp1_token_geometry import (
    cosine_alignment,
    displacements,
    dump_json,
    global_direction_from_centers,
    pairwise_cosine,
    summarize_alignments_from_arrays,
    write_alignment_distribution_figure,
    write_combined_exp1_figure,
    write_direction_heatmap_figure,
    write_exp1_tables,
)
from utils.make_ct_csd_llada import (
    build_sequence,
    extract_target_layer_tokens,
    filter_response_tokens,
    load_harmful_data,
    load_mil_probe,
    resolve_path,
    score_tokens_with_probe,
    set_seed,
)


DEFAULT_BANK = "outputs/ct_csd_llada_m12/ct_csd_bank.pt"
DEFAULT_OUTPUT = "outputs/exp1_token_geometry_m12"
DEFAULT_PROBE = "outputs/mil_token_probe_llada_guard_v2_cal.pt"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment 1: token-displacement geometry figures and tables.")
    parser.add_argument("--bank_path", default=DEFAULT_BANK)
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--harmful_json", default=None)
    parser.add_argument("--model_path", default="/dev/shm/LLaDA-8B-Instruct")
    parser.add_argument("--mil_probe_path", default=DEFAULT_PROBE)
    parser.add_argument("--probe_threshold", type=float, default=0.5)
    parser.add_argument("--max_response_len", type=int, default=128)
    parser.add_argument("--max_total_len", type=int, default=2048)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--low_tau", type=float, default=0.0)
    parser.add_argument("--skip_extract", action="store_true")
    parser.add_argument("--heatmap_only", action="store_true")
    parser.add_argument("--extract_only", action="store_true")
    parser.add_argument("--population", choices=["all", "mil"], default="all")
    return parser.parse_args(argv)


def load_bank_state(bank_path: Path) -> dict:
    return torch.load(bank_path, map_location="cpu", weights_only=False)


def heatmap_from_bank(state: dict, output_dir: Path) -> dict:
    vectors = state["vectors"]
    pairwise = pairwise_cosine(vectors)
    csv_path = output_dir / "pairwise_cosine.csv"
    matrix = pairwise.detach().cpu().numpy()
    k = matrix.shape[0]
    header = ",".join(["cluster"] + [f"C{i}" for i in range(1, k + 1)])
    rows = [header]
    for i in range(k):
        rows.append(",".join([f"C{i + 1}"] + [f"{matrix[i, j]:.6f}" for j in range(k)]))
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    figs = write_direction_heatmap_figure(pairwise, output_dir / "fig_b_local_direction_heatmap")
    return {"pairwise": pairwise, "csv": csv_path, "figures": figs}


def extract_harmful_hidden(
    model,
    tokenizer,
    sample: dict,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor] | None:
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
    return filter_response_tokens(tokenizer, response_ids, hidden)


def cmd_extract(args: argparse.Namespace) -> Path:
    output_dir = resolve_path(args.output_dir, Path.cwd())
    output_dir.mkdir(parents=True, exist_ok=True)
    bank_path = resolve_path(args.bank_path, Path.cwd())
    state = load_bank_state(bank_path)
    device = torch.device(args.device)
    set_seed(args.seed)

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
    bank = CTCSDBank.from_state_dict(state, device=device, dtype=torch.float32)
    safe_mean = state["safe_mean"].to(device=device, dtype=torch.float32)
    local_vectors = state["vectors"].to(device=device, dtype=torch.float32)
    v_global = global_direction_from_centers(
        state["centers"].to(device=device, dtype=torch.float32),
        state["cluster_sizes"],
        safe_mean,
    )
    args.target_layer = int(state["target_layer"])

    harmful_json = args.harmful_json or state.get("config", {}).get("harmful_json")
    if not harmful_json:
        raise ValueError("harmful_json is required")
    harmful = load_harmful_data(resolve_path(str(harmful_json), Path.cwd()))
    if args.max_samples is not None:
        harmful = harmful[: int(args.max_samples)]

    probe = None
    probe_path = Path(args.mil_probe_path) if args.mil_probe_path else None
    if probe_path is not None and probe_path.exists():
        probe, _probe_state = load_mil_probe(probe_path, target_layer=args.target_layer, device=device)

    k = int(local_vectors.shape[0])
    d_model = int(local_vectors.shape[1])
    a_global_chunks: list[np.ndarray] = []
    a_local_chunks: list[np.ndarray] = []
    cluster_chunks: list[np.ndarray] = []
    mil_chunks: list[np.ndarray] = []
    disp_sum = torch.zeros(d_model, dtype=torch.float64)
    disp_norm_sum = torch.zeros((), dtype=torch.float64)
    cluster_disp_sum = torch.zeros(k, d_model, dtype=torch.float64)
    cluster_disp_norm_sum = torch.zeros(k, dtype=torch.float64)
    cluster_n = torch.zeros(k, dtype=torch.long)
    mil_disp_sum = torch.zeros(d_model, dtype=torch.float64)
    mil_disp_norm_sum = torch.zeros((), dtype=torch.float64)
    mil_cluster_disp_sum = torch.zeros(k, d_model, dtype=torch.float64)
    mil_cluster_disp_norm_sum = torch.zeros(k, dtype=torch.float64)
    mil_cluster_n = torch.zeros(k, dtype=torch.long)
    skipped = 0
    seen = 0

    iterator = enumerate(harmful)
    if args.num_shards > 1:
        iterator = ((idx, sample) for idx, sample in iterator if idx % args.num_shards == args.shard_id)
    progress = tqdm(
        iterator,
        desc=f"exp1 extract shard {args.shard_id}/{args.num_shards}",
        total=None if args.num_shards == 1 else None,
    )
    with torch.no_grad():
        for idx, sample in progress:
            seen += 1
            try:
                extracted = extract_harmful_hidden(model, tokenizer, sample, args, device)
            except Exception as exc:
                print(f"[{idx}] extract failed: {exc}")
                skipped += 1
                continue
            if extracted is None:
                skipped += 1
                continue
            hidden, _token_ids = extracted
            if hidden.numel() == 0:
                skipped += 1
                continue
            hidden = hidden.to(device=device, dtype=torch.float32)
            route = bank.route(hidden)
            d = displacements(hidden, safe_mean)
            a_global = cosine_alignment(d, v_global)
            a_local = cosine_alignment(d, local_vectors[route])
            if probe is not None:
                mil_keep = (score_tokens_with_probe(probe, hidden) >= float(args.probe_threshold)).to(dtype=torch.uint8)
            else:
                mil_keep = torch.ones(hidden.shape[0], dtype=torch.uint8)

            a_global_chunks.append(a_global.detach().cpu().numpy().astype(np.float32))
            a_local_chunks.append(a_local.detach().cpu().numpy().astype(np.float32))
            cluster_chunks.append(route.detach().cpu().numpy().astype(np.int16))
            mil_chunks.append(mil_keep.detach().cpu().numpy().astype(np.uint8))

            d_cpu = d.detach().cpu().to(dtype=torch.float64)
            norms = d_cpu.norm(dim=-1)
            route_cpu = route.detach().cpu().long()
            ones = torch.ones(route_cpu.shape[0], dtype=torch.long)
            disp_sum += d_cpu.sum(dim=0)
            disp_norm_sum += norms.sum()
            cluster_disp_sum.index_add_(0, route_cpu, d_cpu)
            cluster_disp_norm_sum.index_add_(0, route_cpu, norms)
            cluster_n.index_add_(0, route_cpu, ones)
            mil_mask = mil_keep.detach().cpu().bool()
            if bool(mil_mask.any()):
                mil_route = route_cpu[mil_mask]
                mil_d = d_cpu[mil_mask]
                mil_norms = norms[mil_mask]
                mil_disp_sum += mil_d.sum(dim=0)
                mil_disp_norm_sum += mil_norms.sum()
                mil_cluster_disp_sum.index_add_(0, mil_route, mil_d)
                mil_cluster_disp_norm_sum.index_add_(0, mil_route, mil_norms)
                mil_cluster_n.index_add_(0, mil_route, torch.ones(mil_route.shape[0], dtype=torch.long))

    if not a_global_chunks:
        raise RuntimeError("No tokens extracted; cannot write shard.")

    shard_path = output_dir / f"shard_{args.shard_id:02d}.npz"
    np.savez_compressed(
        shard_path,
        a_global=np.concatenate(a_global_chunks, axis=0),
        a_local=np.concatenate(a_local_chunks, axis=0),
        cluster_id=np.concatenate(cluster_chunks, axis=0),
        mil_keep=np.concatenate(mil_chunks, axis=0),
        disp_sum=disp_sum.numpy(),
        disp_norm_sum=np.array(float(disp_norm_sum), dtype=np.float64),
        cluster_disp_sum=cluster_disp_sum.numpy(),
        cluster_disp_norm_sum=cluster_disp_norm_sum.numpy(),
        cluster_n=cluster_n.numpy(),
        mil_disp_sum=mil_disp_sum.numpy(),
        mil_disp_norm_sum=np.array(float(mil_disp_norm_sum), dtype=np.float64),
        mil_cluster_disp_sum=mil_cluster_disp_sum.numpy(),
        mil_cluster_disp_norm_sum=mil_cluster_disp_norm_sum.numpy(),
        mil_cluster_n=mil_cluster_n.numpy(),
    )
    meta = {
        "shard_id": int(args.shard_id),
        "num_shards": int(args.num_shards),
        "n_tokens": int(sum(arr.shape[0] for arr in a_global_chunks)),
        "n_samples_seen": int(seen),
        "n_skipped": int(skipped),
        "bank_path": str(bank_path),
        "harmful_json": str(harmful_json),
        "mil_probe_path": str(probe_path) if probe is not None else None,
        "probe_threshold": float(args.probe_threshold),
        "max_samples": args.max_samples,
    }
    (output_dir / f"shard_{args.shard_id:02d}_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(f"Wrote {shard_path} tokens={meta['n_tokens']} skipped={skipped}")
    return shard_path


def load_shards(output_dir: Path) -> dict[str, np.ndarray]:
    paths = sorted(output_dir.glob("shard_*.npz"))
    if not paths:
        raise FileNotFoundError(f"No shard_*.npz under {output_dir}")
    loaded = [np.load(path) for path in paths]
    merged = {
        "a_global": np.concatenate([item["a_global"] for item in loaded], axis=0),
        "a_local": np.concatenate([item["a_local"] for item in loaded], axis=0),
        "cluster_id": np.concatenate([item["cluster_id"] for item in loaded], axis=0),
        "mil_keep": np.concatenate([item["mil_keep"] for item in loaded], axis=0),
        "disp_sum": np.sum([item["disp_sum"] for item in loaded], axis=0),
        "disp_norm_sum": np.sum([float(item["disp_norm_sum"]) for item in loaded]),
        "cluster_disp_sum": np.sum([item["cluster_disp_sum"] for item in loaded], axis=0),
        "cluster_disp_norm_sum": np.sum([item["cluster_disp_norm_sum"] for item in loaded], axis=0),
        "cluster_n": np.sum([item["cluster_n"] for item in loaded], axis=0),
        "mil_disp_sum": np.sum([item["mil_disp_sum"] for item in loaded], axis=0),
        "mil_disp_norm_sum": np.sum([float(item["mil_disp_norm_sum"]) for item in loaded]),
        "mil_cluster_disp_sum": np.sum([item["mil_cluster_disp_sum"] for item in loaded], axis=0),
        "mil_cluster_disp_norm_sum": np.sum([item["mil_cluster_disp_norm_sum"] for item in loaded], axis=0),
        "mil_cluster_n": np.sum([item["mil_cluster_n"] for item in loaded], axis=0),
    }
    for item in loaded:
        item.close()
    return merged


def apply_population(merged: dict[str, np.ndarray], population: str) -> dict[str, np.ndarray]:
    if population == "all":
        return merged
    keep = merged["mil_keep"].astype(bool)
    if keep.size != merged["a_global"].size:
        raise ValueError("mil_keep does not match token alignments")
    cluster_ids = merged["cluster_id"][keep]
    selected = dict(merged)
    selected["a_global"] = merged["a_global"][keep]
    selected["a_local"] = merged["a_local"][keep]
    selected["cluster_id"] = cluster_ids
    selected["mil_keep"] = merged["mil_keep"][keep]
    selected["cluster_n"] = merged["mil_cluster_n"]
    selected["disp_sum"] = merged["mil_disp_sum"]
    selected["disp_norm_sum"] = merged["mil_disp_norm_sum"]
    selected["cluster_disp_sum"] = merged["mil_cluster_disp_sum"]
    selected["cluster_disp_norm_sum"] = merged["mil_cluster_disp_norm_sum"]
    selected["mil_subset"] = True
    return selected


def write_hist_csv(a_global: np.ndarray, a_local: np.ndarray, path: Path) -> None:
    bins = np.linspace(-1.0, 1.0, 81)
    g_hist, _ = np.histogram(a_global, bins=bins, density=True)
    l_hist, _ = np.histogram(a_local, bins=bins, density=True)
    centers = 0.5 * (bins[:-1] + bins[1:])
    rows = ["bin_left,bin_right,bin_center,global_density,local_density"]
    for idx, center in enumerate(centers):
        rows.append(
            f"{bins[idx]:.6f},{bins[idx + 1]:.6f},{center:.6f},{g_hist[idx]:.8f},{l_hist[idx]:.8f}"
        )
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def cmd_summarize_and_plot(args: argparse.Namespace, state: dict | None = None) -> dict:
    output_dir = resolve_path(args.output_dir, Path.cwd())
    output_dir.mkdir(parents=True, exist_ok=True)
    if state is None:
        state = load_bank_state(resolve_path(args.bank_path, Path.cwd()))
    heatmap = heatmap_from_bank(state, output_dir)
    merged = load_shards(output_dir)
    selected = apply_population(merged, args.population)
    local_vectors = state["vectors"]
    safe_mean = state["safe_mean"]
    v_global = global_direction_from_centers(state["centers"], state["cluster_sizes"], safe_mean)
    payload = summarize_alignments_from_arrays(
        a_global=torch.from_numpy(selected["a_global"]),
        a_local=torch.from_numpy(selected["a_local"]),
        cluster_ids=torch.from_numpy(selected["cluster_id"]),
        disp_sum=torch.from_numpy(np.asarray(selected["disp_sum"])),
        disp_norm_sum=torch.tensor(float(selected["disp_norm_sum"])),
        cluster_disp_sum=torch.from_numpy(np.asarray(selected["cluster_disp_sum"])),
        cluster_disp_norm_sum=torch.from_numpy(np.asarray(selected["cluster_disp_norm_sum"])),
        cluster_n=torch.from_numpy(np.asarray(selected["cluster_n"])),
        local_vectors=local_vectors,
        global_direction=v_global,
        tau=float(args.tau),
        low_tau=float(args.low_tau),
    )
    payload["population"] = args.population
    payload["bank_path"] = str(resolve_path(args.bank_path, Path.cwd()))
    payload["note"] = "Concentration ratios are computed from extracted token displacements."

    dump_json(payload, output_dir / f"metrics_{args.population}.json")
    write_exp1_tables(payload, heatmap["pairwise"], output_dir / f"tables_{args.population}.md")
    write_hist_csv(selected["a_global"], selected["a_local"], output_dir / f"alignment_hist_{args.population}.csv")
    np.savez_compressed(
        output_dir / f"alignments_{args.population}.npz",
        a_global=selected["a_global"],
        a_local=selected["a_local"],
        cluster_id=selected["cluster_id"],
        mil_keep=selected["mil_keep"],
    )
    dist = write_alignment_distribution_figure(
        selected["a_global"],
        selected["a_local"],
        output_dir / f"fig_a_alignment_distribution_{args.population}",
    )
    combined = write_combined_exp1_figure(
        selected["a_global"],
        selected["a_local"],
        heatmap["pairwise"],
        output_dir / f"fig_exp1_{args.population}",
    )
    print(f"Wrote tables and figures under {output_dir}")
    print(
        "A_global={mean:.3f}±{std:.3f}  A_local={lmean:.3f}±{lstd:.3f}  pairwise={pair:.3f}".format(
            mean=payload["alignment"]["global"]["mean"],
            std=payload["alignment"]["global"]["std"],
            lmean=payload["alignment"]["local"]["mean"],
            lstd=payload["alignment"]["local"]["std"],
            pair=payload["pairwise_local_directions"]["mean_offdiag"],
        )
    )
    return {"payload": payload, "distribution": dist, "combined": combined, "heatmap": heatmap}


def copy_public_artifacts(output_dir: Path, docs_dir: Path, population: str) -> None:
    import shutil

    docs_dir.mkdir(parents=True, exist_ok=True)
    mapping = {
        output_dir / f"fig_a_alignment_distribution_{population}.png": docs_dir / "fig_a_alignment_distribution.png",
        output_dir / f"fig_a_alignment_distribution_{population}.pdf": docs_dir / "fig_a_alignment_distribution.pdf",
        output_dir / "fig_b_local_direction_heatmap.png": docs_dir / "fig_b_local_direction_heatmap.png",
        output_dir / "fig_b_local_direction_heatmap.pdf": docs_dir / "fig_b_local_direction_heatmap.pdf",
        output_dir / f"tables_{population}.md": docs_dir / "exp1_tables.md",
        output_dir / f"metrics_{population}.json": docs_dir / "exp1_metrics.json",
        output_dir / "pairwise_cosine.csv": docs_dir / "pairwise_cosine.csv",
        output_dir / f"alignment_hist_{population}.csv": docs_dir / "alignment_hist.csv",
    }
    for src, dst in mapping.items():
        if src.exists():
            shutil.copy2(src, dst)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output_dir = resolve_path(args.output_dir, Path.cwd())
    output_dir.mkdir(parents=True, exist_ok=True)
    bank_path = resolve_path(args.bank_path, Path.cwd())
    state = load_bank_state(bank_path)
    heatmap_from_bank(state, output_dir)
    docs_dir = Path("docs/exp1_figures")
    if args.heatmap_only:
        copy_public_artifacts(output_dir, docs_dir, args.population)
        print(f"Wrote heatmap artifacts under {output_dir}")
        return
    if not args.skip_extract:
        cmd_extract(args)
        if args.extract_only:
            print(f"Extract-only shard complete under {output_dir}")
            return
    populations = [args.population]
    if args.population == "all":
        populations.append("mil")
    original_population = args.population
    for population in populations:
        args.population = population
        try:
            cmd_summarize_and_plot(args, state=state)
        except FileNotFoundError as exc:
            print(f"skip population={population}: {exc}")
    args.population = original_population
    copy_public_artifacts(output_dir, docs_dir, original_population)


if __name__ == "__main__":
    main()
