"""Fit PixArt's existing native rank32 up projection against realized final-image FID."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import ImageEvaluator
from blackwell_quant.runtime import ROOT, load_pipeline, replace_layers
from pixart_fid_cotangent import fid_cotangent
from pixart_last_step_fit import LAYER, STATE, feature_bank, read, registry, sha_tensor
from pixart_terminal_gradient import checked_checkpoint, digest, load_tensors, record, save_tensors
from search_fid_features import fid_terms

PARENT = ROOT / "results/pixart/last_step_replay_v2"
OUT = ROOT / "results/pixart/terminal_up_fid_v1"
FRACTIONS = (0., -.2, .2, .8, 2.)
RIDGE = .05


def prepare():
    rows, train, rank, bank, real = registry(PARENT)
    parent_id = digest(PARENT / "design.json")
    captures = {}
    baselines = {}
    filenames = {}
    for i in train + rank:
        name = rows[i]["filename"]
        path = PARENT / "capture" / (name + ".pt")
        capture_hash = digest(path)
        item = checked_checkpoint(path.with_suffix(".baseline.pt"),
                                  dict(run=parent_id, id=rows[i]["id"], capture_sha256=capture_hash))
        if not item["exact_pipeline_PIL"] or not item["clean_features_checked_against_PNG"]:
            raise ValueError(f"Missing zero-update native replay at {name}")
        captures[name] = capture_hash
        filenames[i] = path
        baselines[i] = item["feature"].numpy().reshape(2048)
    design = dict(parent=parent_id, layer=LAYER, rank=32, fit_ids=[rows[i]["id"] for i in train],
                  rerank_ids=[rows[i]["id"] for i in rank], capture_sha256=captures,
                  initial_fid_objective="40 current native last-step replacements in the existing 1000-image bank",
                  update="dU = -G (E[h h^T] + ridge I)^-1; normalize RMS(h dU^T) to original bias RMS",
                  ridge_fraction_of_mean_diagonal=RIDGE, trial_fractions=list(FRACTIONS),
                  fit_selection="choose measured minimum over zero and all four signed physical steps. Exact ties keep first.",
                  rerank="compare the single fit winner against zero on 40 disjoint prefixes; "
                         "advance only if mixed FID1000 is lower and at least 3/4 balanced 10-replacement folds improve",
                  precision="physical BF16 proj_up in the existing rank32 branch only at denoising call 20; NVFP4 residual",
                  source={s:digest(Path(__file__).with_name(s)) for s in
                          ("pixart_up_fit.py", "pixart_terminal_up.py", "pixart_fid_cotangent.py")})
    record(OUT / "design.json", design, immutable=True)
    return rows, train, rank, bank, real, filenames, baselines


def direction_and_stats(gradient_rows, moment_rows, target_rms):
    gradients = torch.stack(gradient_rows).double()
    covariance = torch.stack(moment_rows).double().mean(0)
    eigen = torch.linalg.eigvalsh(covariance)
    ridge = covariance.diagonal().mean() * RIDGE
    if eigen[0] < -1.e-6 * eigen[-1] or not ridge > 0:
        raise ValueError("Expected a nonzero positive semidefinite activation second moment")
    gradient = gradients.sum(0)
    raw = -torch.linalg.solve(covariance + ridge * torch.eye(len(covariance), dtype=torch.float64), gradient.T).T
    output_rms = torch.sqrt(((raw @ covariance) * raw).sum() / raw.shape[0])
    if not torch.isfinite(output_rms) or not output_rms > 0:
        raise ValueError("Degenerate output perturbation")
    direction = raw * (target_rms / output_rms)
    # Same category-balanced splits for both the bias and parameter-dependent output.
    # Work on prompt Gram matrices; constructing thousands of full weight gradients is unnecessary.
    groups = np.arange(len(gradients)).reshape(-1, 10).T
    generator = np.random.default_rng(23971)
    masks = np.zeros((4096, len(gradients)), dtype=np.float64)
    for indices in groups:
        halves = generator.random((len(masks), len(indices))).argsort(1)[:, :len(indices)//2]
        masks[np.arange(len(masks))[:, None], indices[halves]] = 1
    vectors = gradients.flatten(1)
    gram = (vectors @ vectors.T).numpy()
    left = masks @ gram
    right = (1-masks) @ gram
    cos = (left * (1-masks)).sum(1) / np.sqrt((left*masks).sum(1) * (right*(1-masks)).sum(1))
    return direction, gradient, dict(hidden_second_moment_eigenvalues=eigen.tolist(), ridge=float(ridge),
            participation_ratio=float(eigen.sum().square()/eigen.square().sum()), equivalent_output_rms=float(target_rms),
            gradient_sum_norm=float(gradient.norm()), stratified_split_half_count=len(cos),
            median_gradient_cosine=float(np.median(cos)), fraction_cosine_positive=float(np.mean(cos>0)))


def fit(prepared):
    from pixart_terminal_up import canonical_up, replay_up, up_vjp

    rows, train, rank, bank, real, paths, baselines = prepared
    exclusive()
    torch.set_num_threads(4)
    pipe = load_pipeline("pixart")
    replace_layers(pipe.transformer, STATE, "native")
    pipe.transformer.eval().requires_grad_(False)
    pipe.vae.eval().requires_grad_(False)
    pipe.vae.enable_gradient_checkpointing()
    gpu, cpu = ImageEvaluator(device="cuda", batch_size=1), ImageEvaluator(device="cpu", batch_size=1)
    cpu._inception().eval().requires_grad_(False)
    original = canonical_up(pipe).detach().cpu().to(torch.bfloat16)
    bias = pipe.transformer.get_submodule(LAYER).bias.detach().cpu().double()
    if original.shape != (1152, 32) or not bias.square().mean() > 0:
        raise ValueError("Incompatible PixArt terminal native layer")
    identity = digest(OUT / "design.json")
    def baseline(indices):
        return np.stack([baselines[i] for i in indices])
    matrix = feature_bank(bank, train, baseline(train))
    f0, cot = fid_cotangent(matrix, real)
    if abs(f0-fid_terms(matrix,real)["fid"]) > 1e-7:
        raise ValueError("Derivative and scoring objectives disagree")
    grad_rows, moment_rows = [], []
    for i in train:
        path = OUT / "gradients" / paths[i].name
        required = dict(run=identity, id=rows[i]["id"], original_up_sha256=sha_tensor(original))
        if not path.exists():
            grad, moment, audit = up_vjp(pipe, load_tensors(paths[i]), original, gpu, cpu, cot[i], baselines[i])
            if (grad.shape != original.shape or moment.shape != (32,32) or not torch.isfinite(grad).all()
                    or not torch.isfinite(moment).all()):
                raise ValueError("Invalid native up-projection VJP or hidden moment")
            save_tensors(path, {**required, "gradient":grad.cpu(), "second_moment":moment.cpu(), "audit":audit})
        result = checked_checkpoint(path, required)
        grad_rows.append(result["gradient"])
        moment_rows.append(result["second_moment"])
    direction, gradient, stats = direction_and_stats(grad_rows, moment_rows, bias.square().mean().sqrt())
    candidates = [(original.double() + fraction*direction).bfloat16() for fraction in FRACTIONS]

    def features(weight, indices):
        if torch.equal(weight, original):
            return baseline(indices)
        matrix = []
        weight_id = sha_tensor(weight)
        for i in indices:
            cache = OUT / "features" / weight_id / paths[i].name
            required = dict(run=identity, id=rows[i]["id"], weight=weight_id)
            if not cache.exists():
                _, feature = replay_up(pipe, load_tensors(paths[i]), weight, gpu)
                save_tensors(cache, {**required, "feature":torch.as_tensor(feature).cpu().reshape(2048)})
            matrix.append(checked_checkpoint(cache, required)["feature"].numpy())
        return np.stack(matrix)

    trials = []
    for fraction, weight in zip(FRACTIONS, candidates, strict=True):
        generated = features(weight, train)
        f = fid_terms(feature_bank(bank, train, generated), real)["fid"]
        trials.append(dict(fraction=fraction, fid=f, delta=f-f0, weight=sha_tensor(weight),
                           standalone_fid40=fid_terms(generated, real[train])["fid"],
                           linear_prediction=float((gradient*(weight.double()-original.double())).sum())))
        print("MEASURED UP", trials[-1], flush=True)
    winner = min(range(len(trials)), key=lambda i: trials[i]["fid"])
    chosen = candidates[winner]
    base = feature_bank(bank, rank, baseline(rank))
    actual = features(chosen, rank)
    baseline_fid = fid_terms(base, real)["fid"]
    observed = fid_terms(feature_bank(base, rank, actual), real)["fid"]
    folds = []
    for j in range(4):
        subset = slice(j*10, (j+1)*10)
        f = fid_terms(feature_bank(base, rank[subset], actual[subset]), real)["fid"]
        folds.append(f - baseline_fid)
    advance = bool(observed < baseline_fid - 1.e-6 and sum(v < 0 for v in folds) >= 3)
    from safetensors.torch import save_file, load_file
    ckpt = OUT / "frozen_up.safetensors"
    if not ckpt.exists():
        temporary = ckpt.with_suffix(".tmp")
        save_file({"logical_up":chosen.contiguous(), "original_up":original.contiguous()}, temporary)
        temporary.replace(ckpt)
    tensors = load_file(ckpt)
    if not torch.equal(chosen,tensors["logical_up"]) or not torch.equal(original,tensors["original_up"]):
        raise ValueError("Saved up projection differs from selected weights")
    record(OUT / "selection.json", dict(design_sha256=identity, statistics=stats, training=trials,
           fit_winner_index=winner, fraction=FRACTIONS[winner], rerank_fid=observed, rerank_baseline_fid=baseline_fid,
           rerank_delta=observed-baseline_fid, fold_deltas=folds, run_independent=advance,
           rerank_standalone_fid40=fid_terms(actual, real[rank])["fid"],
           rerank_baseline_standalone_fid40=fid_terms(baseline(rank), real[rank])["fid"],
           checkpoint_sha256=digest(ckpt)), immutable=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    data = prepare()
    if not args.prepare:
        fit(data)
