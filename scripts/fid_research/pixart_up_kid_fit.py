"""Matched PixArt rank32 experiment driven by paired cubic-kernel KID differences."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from benchmark_frozen_runs import exclusive
from benchmark_paired_objectives import PairedKID
from blackwell_quant.evaluation import ImageEvaluator
from blackwell_quant.runtime import ROOT, load_pipeline, replace_layers
from pixart_last_step_fit import LAYER, STATE, feature_bank, read, sha_tensor
from pixart_terminal_gradient import checked_checkpoint, digest, load_tensors, record, save_tensors
from pixart_up_fit import FRACTIONS, OUT as FID_OUT, PARENT, direction_and_stats, prepare as fid_prepare
from search_fid_features import fid_terms

OUT = ROOT / "results/pixart/terminal_up_kid_v1"


def anchor_indices(n, train, rank):
    indices = np.setdiff1d(np.arange(n), train + rank)
    if len(train) != 40 or len(rank) != 40 or len(indices) != 920:
        raise ValueError("Expected a disjoint 920/40/40 partition of 1000 prompts")
    return indices


def prepare():
    prepared = fid_prepare()
    rows, train, rank, bank, real, _, _ = prepared
    anchor = anchor_indices(len(bank), train, rank)
    if bank.shape != real.shape or bank.shape != (1000, 2048):
        raise ValueError("Unexpected Inception feature bank geometry")
    spec = dict(estimator="unscaled paired KID difference, unbiased off-diagonal query U-statistic; "
                          "cubic kernel (1 + x.y/2048)^3; fixed unmodified original and MJHQ anchor means",
                matched_fid_design_sha256=digest(FID_OUT/"design.json"), parent_sha256=digest(PARENT/"design.json"),
                fit_ids=[rows[i]["id"] for i in train], rerank_ids=[rows[i]["id"] for i in rank],
                anchor_ids=[rows[i]["id"] for i in anchor], fractions=list(FRACTIONS),
                update="differentiate the paired KID at zero, apply the FID arm's second-moment preconditioner, "
                       "original bias-RMS output budget and physical BF16 rounding",
                fit_selection="five signed fractions in fixed order; choose minimum measured paired KID, first wins ties",
                rerank="single fit winner vs zero; compute paired KID on 40 disjoint queries, and on four fixed "
                       "balanced groups of ten. Advance only if full KID delta < -1e-12 and >=3/4 folds are negative. "
                       "Rerank FID40 and mixed FID1000 are reported independently of the decision.",
                checkpoint="frozen_up stores the fitted winner, as in the FID arm. run_independent=false retains "
                           "original for deployment. Selection uses only KID.",
                budget="40 terminal VJPs, up to four nonzero changes x 40 train replays, up to 40 rerank replays",
                source={s:digest(Path(__file__).with_name(s)) for s in ("pixart_up_kid_fit.py","pixart_up_fit.py",
                       "pixart_terminal_up.py","benchmark_paired_objectives.py")})
    path = OUT/"design.json"
    if path.exists():
        if read(path)["design"] != spec:
            raise ValueError("KID registration changed")
    else:
        if (OUT/"selection.json").exists() or (OUT/"gradients").exists() or (OUT/"features").exists():
            raise ValueError("Cannot register after KID candidates exist")
        record(path, {"registered_utc":datetime.now(timezone.utc).isoformat(), "design":spec}, immutable=True)
    return prepared


def origin_cotangent(baseline, anchor_base, anchor_real):
    """First derivative at c=b; the quadratic U-statistic term has zero derivative."""
    b, ab, ar = (np.asarray(x, dtype=np.float64) for x in (baseline, anchor_base, anchor_real))
    q, d = b.shape
    if (q < 2 or ab.ndim != 2 or ab.shape != ar.shape or ab.shape[1] != d or not len(ab)
            or not all(np.isfinite(x).all() for x in (b, ab, ar))):
        raise ValueError("Incompatible query or anchor features")
    def derivative(anchor):
        return (1.0 + b @ anchor.T / d)**2 @ anchor / len(anchor)
    return (6.0 / (q*d)) * (derivative(ab) - derivative(ar))


def fit(data):
    from pixart_terminal_up import canonical_up, replay_up, up_vjp

    rows, train, rank, bank, real, paths, baselines = data
    anchor = anchor_indices(len(bank), train, rank)
    ab, ar = bank[anchor].astype(np.float64), real[anchor].astype(np.float64)
    exclusive()
    torch.set_num_threads(4)
    pipe = load_pipeline("pixart")
    replace_layers(pipe.transformer, STATE, "native")
    pipe.transformer.eval().requires_grad_(False)
    pipe.vae.eval().requires_grad_(False)
    pipe.vae.enable_gradient_checkpointing()
    gpu, cpu = ImageEvaluator(device="cuda", batch_size=1), ImageEvaluator(device="cpu", batch_size=1)
    cpu._inception().eval().requires_grad_(False)
    original = canonical_up(pipe)
    bias = pipe.transformer.get_submodule(LAYER).bias.detach().cpu().double()
    run = digest(OUT/"design.json")
    original_id = sha_tensor(original)

    def base(indices):
        return np.stack([baselines[i] for i in indices]).astype(np.float64)

    def features(weight, indices):
        if torch.equal(weight, original):
            return base(indices)
        vectors = []
        weight_id = sha_tensor(weight)
        for i in indices:
            cache = OUT/"features"/weight_id/paths[i].name
            required = dict(run=run, id=rows[i]["id"], weight=weight_id)
            if not cache.exists():
                _, feature = replay_up(pipe, load_tensors(paths[i]), weight, gpu)
                save_tensors(cache, {**required, "feature":torch.as_tensor(feature).reshape(2048).cpu()})
            vectors.append(checked_checkpoint(cache, required)["feature"].numpy())
        return np.stack(vectors).astype(np.float64)

    train_base = base(train)
    cot = origin_cotangent(train_base, ab, ar)
    gradients, moments = [], []
    for i, row_grad in zip(train, cot, strict=True):
        cache = OUT/"gradients"/paths[i].name
        required = dict(run=run, id=rows[i]["id"], original_up_sha256=original_id,
                        cotangent_sha256=sha_tensor(torch.from_numpy(row_grad)))
        if not cache.exists():
            grad, moment, audit = up_vjp(pipe, load_tensors(paths[i]), original, gpu, cpu, row_grad, baselines[i])
            save_tensors(cache, {**required, "gradient":grad, "second_moment":moment, "audit":audit})
        item = checked_checkpoint(cache, required)
        gradients.append(item["gradient"])
        moments.append(item["second_moment"])
    direction, gradient, stats = direction_and_stats(gradients, moments, bias.square().mean().sqrt())
    weights = [(original.double()+fraction*direction).bfloat16() for fraction in FRACTIONS]

    def fid(indices, values):
        return fid_terms(feature_bank(bank, indices, values), real)["fid"]

    train_fid0 = fid(train, train_base)
    ix = np.arange(len(train))
    trials = []
    for fraction, weight in zip(FRACTIONS, weights, strict=True):
        actual = features(weight, train)
        score = PairedKID(actual, train_base, ab, ar)(ix)
        f = fid(train, actual)
        trials.append(dict(fraction=fraction, kid_delta=score, fid=f, fid_delta=f-train_fid0,
                           standalone_fid40=fid_terms(actual, real[train])["fid"], weight=sha_tensor(weight),
                           linear_prediction_kid=float((gradient*(weight.double()-original.double())).sum())))
        print("MEASURED PAIRED KID", trials[-1], flush=True)
    if abs(trials[0]["kid_delta"]) > 1.e-14:
        raise ValueError("Paired KID no-op differs from zero")
    winner = min(range(len(trials)), key=lambda j:trials[j]["kid_delta"])
    chosen = weights[winner]
    rank_base, actual = base(rank), features(chosen, rank)
    metric = PairedKID(actual, rank_base, ab, ar)
    rank_delta = metric(np.arange(len(rank)))
    folds = [metric(np.arange(j*10,(j+1)*10)) for j in range(4)]
    f0, f = fid(rank, rank_base), fid(rank, actual)
    advance = bool(rank_delta < -1.e-12 and sum(x<0 for x in folds) >= 3)
    ckpt = OUT/"frozen_up.safetensors"
    if not ckpt.exists():
        temporary = ckpt.with_suffix(".tmp")
        save_file({"logical_up":chosen.contiguous(), "original_up":original.contiguous()}, str(temporary))
        temporary.replace(ckpt)
    tensors = load_file(str(ckpt), device="cpu")
    if not torch.equal(chosen, tensors["logical_up"]) or not torch.equal(original, tensors["original_up"]):
        raise ValueError("Frozen up matrix differs from fit winner")
    record(OUT/"selection.json", dict(design_sha256=run, statistics=stats, training=trials,
           fit_winner_index=winner, fraction=FRACTIONS[winner], rerank_objective="paired_KID",
           rerank_kid_delta=rank_delta, rerank_baseline_kid_delta=0., fold_deltas=folds, fold_metric="paired_KID",
           rerank_fid=f, rerank_baseline_fid=f0, rerank_fid_delta=f-f0,
           rerank_standalone_fid40=fid_terms(actual, real[rank])["fid"],
           rerank_baseline_standalone_fid40=fid_terms(rank_base, real[rank])["fid"],
           run_independent=advance, checkpoint_sha256=digest(ckpt)), immutable=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    panels = prepare()
    if not args.prepare:
        fit(panels)
