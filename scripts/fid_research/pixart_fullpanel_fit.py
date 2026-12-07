"""Fit native last-step PixArt rank32 up directly to standalone FID400; rerank on FID160."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from audit_next_round_data import lexical
from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import ImageEvaluator, load_manifest
from blackwell_quant.runtime import ROOT, encoder_cache_key, load_pipeline, replace_layers
from pixart_fid_cotangent import fid_cotangent
from pixart_last_step_fit import ANCHOR, CONFIG, LAYER, STATE, Study, draw, read, registry, sha_tensor
from pixart_terminal_gradient import checked_checkpoint, digest, load_tensors, record, save_tensors
from pixart_up_fit import FRACTIONS, PARENT, RIDGE, direction_and_stats
from search_fid_features import fid_terms

OUT = ROOT / "results/pixart/fullpanel_up_fid400_v1"
SIZES = (40, 100, 200, 400)
HALVES = 4096


def prepare():
    # registry verifies the prepared MJHQ real feature bank against all source
    # image digests and validates native-state and runtime hashes. The historical
    # generated bank is unused in this experiment.
    rows, _, _, _, real = registry(PARENT)
    parent = read(PARENT/"design.json")
    excluded = set(parent["old_excluded_ids"] + parent["fit_ids"] + parent["rerank_ids"])
    train = draw(rows, "pixart-fullpanel-up-fid400-v1/fit", 40, excluded)
    rank = draw(rows, "pixart-fullpanel-up-fid400-v1/rank", 16, excluded | {rows[i]["id"] for i in train})
    selected = [rows[i] for i in train+rank]
    ids = {r["id"] for r in selected}
    prompts = {lexical(r["prompt"]) for r in selected}
    for name in ("search400", "verification2000", "final5000"):
        other = load_manifest(ANCHOR.with_name(name+".json"))
        if ids & {r["id"] for r in other} or prompts & {lexical(r["prompt"]) for r in other}:
            raise ValueError(f"Fit/rerank overlap with {name}")
    if (len(ids) != 560 or len(prompts) != 560 or ids & excluded or
            sorted(Counter(rows[i]["category"] for i in train).values()) != [40]*10 or
            sorted(Counter(rows[i]["category"] for i in rank).values()) != [16]*10):
        raise ValueError("Expected disjoint 400/160 panels, balanced across ten categories")
    if prompts & {lexical(r["prompt"]) for r in rows if r["id"] in excluded}:
        raise ValueError("Fit/rerank lexically overlap a previous rank, scalar or bias-gradient query")
    src = read(CONFIG)
    artifact = STATE/(LAYER+".pt")
    state = load_tensors(artifact)
    if state["up"].shape != (1152,32) or state["layer"] != LAYER:
        raise ValueError("Missing calibrated original PixArt up")
    data = ROOT/"artifacts/models/pixart"
    actual_models = {str(p.relative_to(data)):digest(p) for sub in ("transformer","vae","scheduler")
                     for p in sorted((data/sub).iterdir()) if p.is_file()}
    real_data = np.asarray(real)
    record(OUT/"fit_manifest.json", [rows[i] for i in train], immutable=True)
    record(OUT/"rerank_manifest.json", [rows[i] for i in rank], immutable=True)
    spec = dict(parent_sha256=digest(PARENT/"design.json"), source_sha256=digest(CONFIG),
                anchor_manifest_sha256=digest(ANCHOR), fit_manifest_sha256=digest(OUT/"fit_manifest.json"),
                rerank_manifest_sha256=digest(OUT/"rerank_manifest.json"), excluded_ids=sorted(excluded),
                native_state_fingerprint=src["state_fingerprint"], original_layer_sha256=digest(artifact),
                original_up_sha256=sha_tensor(state["up"].bfloat16()), deployed_model_files=actual_models,
                original_real_bank_sha256=parent["real_bank_sha256"],
                fit_real_features_sha256=sha_tensor(torch.from_numpy(real_data[train])),
                rerank_real_features_sha256=sha_tensor(torch.from_numpy(real_data[rank])),
                embedding_sha256={r["id"]:digest(ROOT/"artifacts/embeddings/pixart"/(encoder_cache_key(r)+".pt")) for r in selected},
                settings=dict(model="PixArt-Sigma", steps=20, size=1024, guidance=4.5, batch=1, layer=LAYER,
                              dtype="physical BF16 rank32 in native NVFP4 FF", affected_calls=[20]),
                loss="ordinary clean FID400 (unbiased sample covariances). Differentiate all 400 original "
                     "features against the 400 corresponding real MJHQ rows. Same realized native prefix per prompt for all steps.",
                fit_rule="one preconditioned gradient step; actual FID400 minimum over all signed fractions, tie first (zero first)",
                fractions=list(FRACTIONS), ridge_fraction=RIDGE,
                rerank_rule="freeze one fit winner; compare it to original on 160 new complete terminal features per arm. "
                            "Advance if its ordinary standalone FID160 is lower by more than 1e-6. No fold gate or fitting on rerank.",
                direction_diagnostic=dict(sizes=list(SIZES), draws=HALVES, seed=20261207,
                    target="balanced disjoint halves of random subsets. Each row retains its full FID400 cotangent; "
                           "these are conditional split dispersions, not independent confidence intervals."),
                source={s:digest(Path(__file__).with_name(s)) for s in ("pixart_fullpanel_fit.py","pixart_terminal_up.py",
                       "pixart_up_fit.py","pixart_last_step_fit.py","pixart_terminal_packed.py","pixart_fid_cotangent.py")})
    path=OUT/"design.json"
    if path.exists():
        if read(path)["design"] != spec:
            raise ValueError("Registered full-panel design changed")
    else:
        if (OUT/"capture").exists() or (OUT/"selection.json").exists():
            raise ValueError("Cannot register a new design after generating full-panel data")
        record(path, dict(registered_utc=datetime.now(timezone.utc).isoformat(), design=spec), immutable=True)
    return rows, train, rank, real


def gradient_split_sizes(gram, categories, sizes=SIZES, draws=HALVES, seed=20261207):
    groups = [np.flatnonzero(categories == c) for c in sorted(set(categories))]
    if (gram.shape != (len(categories), len(categories)) or not np.isfinite(gram).all()
            or not np.allclose(gram, gram.T)):
        raise ValueError("Expected a finite symmetric per-prompt gradient Gram matrix")
    rng = np.random.default_rng(seed)
    summary = {}
    for n in sizes:
        per_group, remainder = divmod(n, 2*len(groups))
        if remainder or min(map(len,groups)) < 2*per_group or not per_group:
            raise ValueError("Incompatible balanced split size")
        left = np.zeros((draws,len(categories)), dtype=np.float64)
        right = np.zeros_like(left)
        for idx in groups:
            order = rng.random((draws,len(idx))).argsort(1)
            left[np.arange(draws)[:,None], idx[order[:,:per_group]]] = 1
            right[np.arange(draws)[:,None], idx[order[:,per_group:2*per_group]]] = 1
        lhs = left @ gram
        rhs = right @ gram
        denom = np.sqrt((lhs*left).sum(1) * (rhs*right).sum(1))
        if not np.all(denom > 0):
            raise ValueError("Undefined split cosine due to zero group gradient")
        cos = (lhs*right).sum(1)/denom
        summary[str(n)] = dict(quantiles_p10_p50_p90=np.quantile(cos,[.1,.5,.9]).tolist(),
                               positive_fraction=float(np.mean(cos>0)))
    return summary


def fit(data):
    from pixart_terminal_up import canonical_up, replay_up, up_vjp

    rows, train, rank, real = data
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
    design = read(OUT/"design.json")["design"]
    run = digest(OUT/"design.json")
    original_id = sha_tensor(original)
    bias = pipe.transformer.get_submodule(LAYER).bias.detach().cpu().bfloat16()
    if original_id != design["original_up_sha256"] or not bias.square().mean()>0:
        raise ValueError("Installed physical up disagrees with registered artifact")
    study = Study(OUT, rows, run, pipe, gpu, cpu)

    def base(indices):
        feats = study.features(bias, indices, baseline=True)
        if feats.shape != (len(indices),2048):
            raise ValueError("Invalid captured features")
        return feats

    def features(weight, indices):
        if torch.equal(weight, original):
            return base(indices)
        vectors = []
        weight_id = sha_tensor(weight)
        for i in indices:
            source = study.paths[i]
            cache = OUT/"features"/weight_id/source.name
            required = dict(run=run,id=rows[i]["id"],weight=weight_id,capture_sha256=study.hashes[i])
            if not cache.exists():
                _, feature = replay_up(pipe, load_tensors(source), weight, gpu)
                save_tensors(cache,{**required,"feature":torch.as_tensor(feature).cpu().reshape(2048)})
            vectors.append(checked_checkpoint(cache, required)["feature"].numpy())
        return np.stack(vectors)

    study.prepare(train, bias)
    origin = base(train)
    f0, cot = fid_cotangent(origin, real[train])
    if abs(f0-fid_terms(origin,real[train])["fid"])>1.e-7:
        raise ValueError("Standalone FID400 and gradient objective disagree")
    gradients, moments = [], []
    for j,(i, row_gradient) in enumerate(zip(train,cot,strict=True)):
        source = study.paths[i]
        cache = OUT/"gradients"/source.name
        required = dict(run=run,id=rows[i]["id"],original_up_sha256=original_id,capture_sha256=study.hashes[i],
                        cotangent_sha256=sha_tensor(torch.from_numpy(row_gradient)))
        if not cache.exists():
            grad, moment, audit = up_vjp(pipe, load_tensors(source), original, gpu, cpu, row_gradient, origin[j])
            save_tensors(cache,{**required,"gradient":grad,"second_moment":moment,"audit":audit})
        item = checked_checkpoint(cache,required)
        gradients.append(item["gradient"])
        moments.append(item["second_moment"])
    direction,g,stats = direction_and_stats(gradients,moments,bias.double().square().mean().sqrt())
    vectors = torch.stack(gradients).flatten(1).double()
    gram = (vectors@vectors.T).numpy()
    labels = np.array([rows[i]["category"] for i in train])
    stats["split_sizes"] = gradient_split_sizes(gram,labels)
    stats["gram_sha256"] = sha_tensor(torch.from_numpy(gram))
    del vectors, gradients, moments
    record(OUT/"gradient_diagnostics.json",dict(design_sha256=run,statistics=stats),immutable=True)
    weights = [(original.double()+fraction*direction).bfloat16() for fraction in FRACTIONS]
    trials=[]
    for fraction,weight in zip(FRACTIONS,weights,strict=True):
        feats=features(weight,train)
        f=fid_terms(feats,real[train])["fid"]
        trials.append(dict(fraction=fraction,weight=sha_tensor(weight),fid=f,delta=f-f0,
                           linear_prediction=float((g*(weight.double()-original.double())).sum())))
        print("FULL FID400",trials[-1],flush=True)
    winner=min(range(len(trials)),key=lambda j:trials[j]["fid"])
    chosen=weights[winner]
    ckpt=OUT/"frozen_up.safetensors"
    if not ckpt.exists():
        temp=ckpt.with_suffix(".tmp")
        save_file({"logical_up":chosen.contiguous(),"original_up":original.contiguous()},str(temp))
        temp.replace(ckpt)
    saved=load_file(str(ckpt),device="cpu")
    if not torch.equal(saved["logical_up"],chosen) or not torch.equal(saved["original_up"],original):
        raise ValueError("Fit winner changed")
    fit_record=dict(design_sha256=run,fit_count=len(train),training=trials,fit_winner_index=winner,
                    fraction=FRACTIONS[winner],checkpoint_sha256=digest(ckpt))
    record(OUT/"fit_selection.json",fit_record,immutable=True)
    study.prepare(rank,bias)
    baseline=base(rank)
    actual=features(chosen,rank)
    f0=fid_terms(baseline,real[rank])["fid"]
    f=fid_terms(actual,real[rank])["fid"]
    record(OUT/"selection.json",{**fit_record,"fit_selection_sha256":digest(OUT/"fit_selection.json"),
           "rerank_count":len(rank),"rerank_fid":f,"rerank_baseline_fid":f0,"rerank_delta":f-f0,
           "rerank_metric":"standalone_FID160","gradient_statistics_sha256":digest(OUT/"gradient_diagnostics.json"),
           "run_independent":bool(f<f0-1.e-6)},immutable=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare",action="store_true")
    args=parser.parse_args()
    panels=prepare()
    if not args.prepare:
        fit(panels)
