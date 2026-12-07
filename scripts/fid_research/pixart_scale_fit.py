"""Fit one discrete native PixArt FP4 scale update on FID100 and compare on shared FID160."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import ImageEvaluator
from blackwell_quant.runtime import ROOT, load_pipeline, replace_layers
from pixart_fid_cotangent import fid_cotangent
from pixart_fullpanel_fit import OUT as PREFIXES, prepare as fullpanel_prepare
from pixart_last_step_fit import LAYER, STATE, draw, read, sha_tensor
from pixart_terminal_gradient import checked_checkpoint, digest, load_tensors, record, save_tensors
from pixart_terminal_scale import canonical_scales, replay_scales, scale_vjp, step_scales
from search_fid_features import fid_terms

OUT = ROOT / "results/pixart/terminal_scale_fid100_v1"
BUDGETS = (0.0, 0.01, 0.1, 1.0)
SEED = "pixart-terminal-scale-fid100-v1/fit"


def prepare():
    rows, parent_fit, rank, real = fullpanel_prepare()
    candidates = [rows[i] for i in parent_fit]
    train = [parent_fit[j] for j in draw(candidates, SEED, 10)]
    train_ids, rank_ids = [[rows[i]["id"] for i in group] for group in (train, rank)]
    if len(set(train_ids)) != 100 or len(set(rank_ids)) != 160 or set(train_ids) & set(rank_ids):
        raise ValueError("Expected disjoint FID100/FID160 panels")
    scale = load_tensors(STATE / (LAYER + ".pt"))["scales"]
    if scale.shape != (1152, 288) or scale.dtype != torch.float8_e4m3fn:
        raise ValueError("Unexpected scale representation in calibrated checkpoint")
    record(OUT / "fit_manifest.json", [rows[i] for i in train], immutable=True)
    spec = dict(
        parent_sha256=digest(PREFIXES / "design.json"),
        original_scale_sha256=sha_tensor(scale),
        fit_manifest_sha256=digest(OUT / "fit_manifest.json"),
        shared_rerank_manifest_sha256=digest(PREFIXES / "rerank_manifest.json"),
        fit_real_sha256=sha_tensor(torch.from_numpy(real[train])),
        rerank_real_sha256=sha_tensor(torch.from_numpy(real[rank])),
        fit_ids=train_ids,
        rerank_ids=rank_ids,
        sampling_seed=SEED,
        settings=dict(
            layer=LAYER, denoising_call=20, precision="Nunchaku SM120 native NVFP4, only E4M3 weight scales"
        ),
        update="Differentiate the ordinary standalone FID of all 100 generated and 100 matched real features; "
        "sum per-prompt derivatives in physical scale units. Compare a single sparse one-ULP descent update "
        "at each fixed budget. Rank by predicted decrease g*(old-new). Stable row-major ties. "
        "Positive scales stay positive; saturated candidates contribute only feasible improvements.",
        budgets=list(BUDGETS),
        fit_rule="minimum measured FID100; first candidate wins exact ties",
        rerank_rule="freeze one fit winner before scoring the disjoint 160. Advance to independent testing "
        "only if measured FID160 improves by more than 1e-6 compared to the zero update.",
        inference_scope="terminal native scale switch; no change to E2M1 codes, rank or GEMM count",
        evidence="FID160 is a shared method-selection panel with the fullpanel-up study. Cross-method selection "
        "on it requires subsequent independent evaluation. Fixed-prefix replay excludes online timing.",
        budget=dict(
            new_full_trajectories=0, terminal_vjps=100, max_nonzero_fit_replays=300, max_rerank_replays=160
        ),
        sources={
            s: digest(Path(__file__).with_name(s))
            for s in (
                "pixart_scale_fit.py",
                "pixart_terminal_scale.py",
                "pixart_fullpanel_fit.py",
                "pixart_fid_cotangent.py",
            )
        },
        scoring_sha256=digest(ROOT / "scripts/search_fid_features.py"),
    )
    path = OUT / "design.json"
    if path.exists():
        if read(path)["design"] != spec:
            raise ValueError("Registered native scale experiment changed")
    else:
        if any(
            (OUT / name).exists()
            for name in ("gradients", "features", "fit_selection.json", "selection.json")
        ):
            raise ValueError("Cannot register a design after candidate data exist")
        record(path, dict(registered_utc=datetime.now(timezone.utc).isoformat(), design=spec), immutable=True)
    return rows, train, rank, real


def checked_prefixes(rows, indices, parent):
    """Validate the parent's audited baseline and captured-file identity once per panel."""
    entries = {}
    for i in indices:
        row = rows[i]
        path = PREFIXES / "capture" / (row["filename"] + ".pt")
        base = path.with_suffix(".baseline.pt")
        if not path.is_file() or not base.is_file():
            raise FileNotFoundError(f"Parent fullpanel prefix and baseline required for {row['id']}")
        signature = digest(path)
        required = dict(run=parent, id=row["id"], capture_sha256=signature)
        audit = checked_checkpoint(base, required)
        if not audit["exact_pipeline_PIL"] or not audit["clean_features_checked_against_PNG"]:
            raise ValueError(f"Unaudited parent clean feature at {base}")
        feature = audit["feature"].numpy().reshape(-1)
        if feature.shape != (2048,) or not np.isfinite(feature).all():
            raise ValueError(f"Invalid parent clean feature at {base}")
        entries[i] = (path, signature, feature)
    return entries


def fit(data):
    rows, train, rank, real = data
    exclusive()
    torch.set_num_threads(4)
    run = digest(OUT / "design.json")
    design = read(OUT / "design.json")["design"]
    entries = checked_prefixes(rows, train, design["parent_sha256"])
    pipe = load_pipeline("pixart")
    replace_layers(pipe.transformer, STATE, "native")
    pipe.transformer.eval().requires_grad_(False)
    pipe.vae.eval().requires_grad_(False)
    pipe.vae.enable_gradient_checkpointing()
    gpu, cpu = ImageEvaluator(device="cuda", batch_size=1), ImageEvaluator(device="cpu", batch_size=1)
    cpu._inception().eval().requires_grad_(False)
    original = canonical_scales(pipe)
    original_id = sha_tensor(original)
    if original_id != design["original_scale_sha256"]:
        raise ValueError("Installed native scale bytes differ from registered artifact")

    def base(indices):
        return np.stack([entries[i][2] for i in indices])

    def features(scales, indices):
        weight_id = sha_tensor(scales)
        if weight_id == original_id:
            return base(indices)
        output = []
        for i in indices:
            path, signature, _ = entries[i]
            cache = OUT / "features" / weight_id / path.name
            required = dict(run=run, id=rows[i]["id"], weight=weight_id, capture_sha256=signature)
            if not cache.exists():
                _, feature = replay_scales(pipe, load_tensors(path), scales, gpu)
                save_tensors(cache, {**required, "feature": torch.from_numpy(feature).reshape(2048)})
            output.append(checked_checkpoint(cache, required)["feature"].numpy())
        matrix = np.stack(output)
        if matrix.shape != (len(indices), 2048) or not np.isfinite(matrix).all():
            raise ValueError("Invalid native candidate feature matrix")
        return matrix

    matrix = base(train)
    fid0, cot = fid_cotangent(matrix, real[train])
    if abs(fid0 - fid_terms(matrix, real[train])["fid"]) > 1.0e-7:
        raise ValueError("Clean FID100 and the differentiated objective disagree")
    gradient = torch.zeros_like(original, dtype=torch.float64)
    halves = torch.zeros((2, *original.shape), dtype=torch.float64)
    for j, (i, weights) in enumerate(zip(train, cot, strict=True)):
        path, signature, expected = entries[i]
        cache = OUT / "gradients" / path.name
        required = dict(
            run=run,
            id=rows[i]["id"],
            original_scale_sha256=original_id,
            capture_sha256=signature,
            cotangent_sha256=sha_tensor(torch.from_numpy(weights)),
        )
        if not cache.exists():
            g, audit = scale_vjp(pipe, load_tensors(path), original, gpu, cpu, weights, expected)
            save_tensors(cache, {**required, "gradient": g, "audit": audit})
        g = checked_checkpoint(cache, required)["gradient"]
        if (
            g.shape != gradient.shape
            or g.dtype != torch.float32
            or not torch.isfinite(g).all()
            or not g.norm() > 0
        ):
            raise ValueError(f"Invalid physical scale gradient in {cache}")
        gradient += g
        # draw() interleaves ten categories in each round.
        halves[(j // 10) % 2] += g
    cosine = torch.nn.functional.cosine_similarity(halves[0].flatten(), halves[1].flatten(), dim=0)
    trials = []
    candidates = []
    for budget in BUDGETS:
        weight = step_scales(original, gradient, budget)
        delta = weight.double() - original.double()
        f = fid_terms(features(weight, train), real[train])["fid"]
        trials.append(
            dict(
                fraction=budget,
                changed_groups=int(torch.count_nonzero(delta)),
                weight=sha_tensor(weight),
                fid=f,
                delta=f - fid0,
                linear_prediction=float((gradient * delta).sum()),
            )
        )
        print("MEASURED SCALE FID100", trials[-1], flush=True)
        candidates.append(weight)
    winner = min(range(len(trials)), key=lambda j: trials[j]["fid"])
    chosen = candidates[winner]
    checkpoint = OUT / "frozen_scales.safetensors"
    if not checkpoint.exists():
        temporary = checkpoint.with_suffix(".tmp")
        save_file(
            {"logical_scales": chosen.contiguous(), "original_scales": original.contiguous()}, str(temporary)
        )
        temporary.replace(checkpoint)
    saved = load_file(str(checkpoint), device="cpu")
    if (
        sha_tensor(saved["logical_scales"]) != sha_tensor(chosen)
        or sha_tensor(saved["original_scales"]) != original_id
    ):
        raise ValueError("Stored physical scales differ from chosen fit winner")
    fit_result = dict(
        design_sha256=run,
        fit_count=len(train),
        fit_winner_index=winner,
        fraction=BUDGETS[winner],
        training=trials,
        gradient_norm=float(gradient.norm()),
        gradient_split_half_cosine=float(cosine),
        checkpoint_sha256=digest(checkpoint),
    )
    record(OUT / "fit_selection.json", fit_result, immutable=True)
    entries.update(checked_prefixes(rows, rank, design["parent_sha256"]))
    baseline = fid_terms(base(rank), real[rank])["fid"]
    measured = fid_terms(features(chosen, rank), real[rank])["fid"]
    selection = {
        **fit_result,
        "fit_selection_sha256": digest(OUT / "fit_selection.json"),
        "rerank_count": len(rank),
        "rerank_metric": "shared_standalone_FID160",
        "rerank_fid": measured,
        "rerank_baseline_fid": baseline,
        "rerank_delta": measured - baseline,
        "run_independent": bool(measured < baseline - 1.0e-6),
    }
    record(OUT / "selection.json", selection, immutable=True)
    print("RERANK SCALE FID160", measured, baseline, selection["rerank_delta"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepare", action="store_true", help="register the study using CPU without generating candidates"
    )
    args = parser.parse_args()
    data = prepare()
    if not args.prepare:
        fit(data)
