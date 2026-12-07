"""Test whether local text K/V error reductions predict matched-prompt FID pseudovalues."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from safetensors import safe_open
from scipy.stats import rankdata, spearmanr
import torch

from audit_next_round_data import lexical
from blackwell_quant.runtime import ROOT, embedding_provenance
from pixart_kv_fid_search import BASE, KV, OUT as SEARCH, POINTS, candidate_weights, choice, measure
from pixart_last_step_fit import CONFIG, STATE, read, sha_tensor
from pixart_last_step_paired2000 import objhash
from pixart_terminal_gradient import digest, record
from pixart_text_kv_calibrate import OUT as FIT, cache_path, load_calibration
from pixart_text_kv_learning_curve import captions, test_curve
from pixart_text_kv_mask import expand_state, load
from run_experiments import state_fingerprint
from search_fid_features import fid_terms

OUT = SEARCH.parent/"masked_kv_fid200_prompt_association_v1"
TASKS = {"keys":"k","values":"v"}
N_PERM = 9999
SEED = 307942


def inputs():
    run=read(SEARCH/"search/execution.json")
    protocol=read(SEARCH/"protocol.json")
    impl=read(SEARCH/"implementation.json")
    fit=read(FIT/"protocol.json")
    done=read(FIT/"completion.json")
    cfg=read(CONFIG)
    rows=read(SEARCH/"search200.json")
    old=read(FIT/"fit_manifest.json")
    held=read(FIT/"diagnostic_manifest.json")
    if (len(rows)!=200 or Counter(r["category"] for r in rows)!=dict.fromkeys({r["category"] for r in rows},20)
            or len(old)!=250 or len(held)!=60 or len(KV)!=56 or fit["layer_names"]!=KV
            or len({r["id"] for r in rows+old+held})!=510 or len({lexical(r["prompt"]) for r in rows+old+held})!=510
            or (fit["fit_count"],fit["diagnostic_count"],fit["ridge_fraction"])!=(250,60,.05)
            or digest(SEARCH/"search200.json")!=run["manifest_sha256"] or run["manifest_sha256"]!=protocol["search_manifest_sha256"]
            or digest(FIT/"fit_manifest.json")!=fit["fit_manifest_sha256"] or digest(FIT/"diagnostic_manifest.json")!=fit["diagnostic_manifest_sha256"]
            or run["native_config_sha256"]!=digest(CONFIG) or cfg["state_fingerprint"]!=fit["state"] or state_fingerprint(STATE)!=fit["state"]
            or (cfg["execution_kind"],cfg["backend"],cfg["resolution"],cfg["denoising_steps"],cfg["batch_size"])!=("native","native",1024,20,1)
            or fit["source_config_sha256"]!=digest(CONFIG) or cfg["encoder_provenance"]!=embedding_provenance("pixart")
            or fit["encoder_sha256"]!=cfg["encoder_provenance"]["sha256"] or run["stage"]!="search"
            or run["implementation_sha256"]!=digest(SEARCH/"implementation.json") or run["protocol_sha256"]!=digest(SEARCH/"protocol.json")
            or impl["protocol_sha256"]!=run["protocol_sha256"] or impl["calibration_protocol_sha256"]!=digest(FIT/"protocol.json")
            or run["fit_sha256"]!=digest(FIT/"completion.json") or done["status"]!="measured" or done["native_layer_count"]!=56
            or done["diagnostic_count"]!=60 or any(done[k]!=digest(FIT/v) for k,v in (
                ("protocol_sha256","protocol.json"),("fit_sha256","fit.json"),("checkpoint_sha256","weights.safetensors"),("native_contract_sha256","native_contract.json")))
            or any(digest(ROOT/p)!=sig for evidence in (impl["sources"],fit["source"]) for p,sig in evidence.items())
            or any(digest(ROOT/"src/blackwell_quant"/p)!=sig for p,sig in cfg["runtime_sha256"].items())):
        raise ValueError("Source differs from the registered native study and its disjoint calibration/search panels")
    if (any(digest(ROOT/"artifacts/models/pixart"/p)!=v for p,v in impl["model_files"].items())
            or any(digest(STATE/(k+".pt"))!=fit["state_layer_hashes"][k] for k in KV)):
        raise ValueError("Native or teacher checkpoint differs")
    pairs=load_calibration()
    _,aliases,physical=candidate_weights({k:v[0] for k,v in pairs.items()},{k:v[1] for k,v in pairs.items()})
    if (aliases!=run["aliases"] or physical!=run["packed_weights"] or run["arms"]!=list(POINTS)
            or aliases!=dict(zip(POINTS,POINTS,strict=True))):
        raise ValueError("Actual 56-layer calibrated packed weights do not match the five searched physical arms")
    emb={r["id"]:digest(cache_path(r)) for r in rows}
    refs=objhash([digest(Path(r["reference_image"])) for r in rows])
    if (objhash(list(emb.values()))!=run["embeddings_sha256"] or refs!=run["reference_sha256"]
            or refs!=protocol["search_reference_ordered_sha256"] or run["archive_sha256"]!=protocol["archive_sha256"]):
        raise ValueError("Search embeddings or matched references differ")
    return rows,pairs,physical,emb,protocol,fit


def no_outcomes():
    if ((SEARCH/"selection.json").exists() or (SEARCH/"search/selection.json").exists()
            or any((SEARCH/"search/features").glob("*.npz"))):
        raise ValueError("Register and freeze local reductions before image feature scoring or selection exists")


def register(physical,protocol,fit):
    design=dict(tests=["keys","values"],n=200,fit_count=250,study="Retrospective insight from earlier K/V calibration motivates a "
        "prospective association test in the ongoing FID200 search. Register before reading or producing any search feature bank or selection.",
        local="For each arm average the per-element squared error to original BF16 teacher output over valid conditional tokens and output "
              "channels within each of 28 trained K or V projections, then average the 28 equally. X is baseline MSE minus updated MSE.",
        endpoint="For K-only and V-only separately evaluate the full matched-reference FID reduction d=FID(SVD32)-FID(arm). "
                 "Delete row i from SVD32, arm and matched real features together to compute d_-i on 199. Y_i=200*d-199*d_-i. "
                 "Positive X means smaller local MSE and positive Y means a favorable prompt contribution. Pseudovalues depend on "
                 "all 200 prompts; their average need not equal d.",
        association="Two pooled Spearman correlations of X with Y, using average ranks for ties. The prespecified direction is positive. "
                    "For descriptive one-sided permutation references shuffle the X ranks within the 10 prompt categories, 9999 draws "
                    "using the same permutations for both arms. Apply Holm to the two upper-tail permutation p values. No resampling of inference paths.",
        interpretation="All arms use the same prompt/seed and actual native deployment weights. They run independent full native trajectories. "
                       "Execution variability and prompt attributes can contribute. This panel is used for FID selection. No causal interpretation.",
        permutations=N_PERM,permutation_seed=SEED,fit_state=fit["state"],packed_banks=physical,scorer=protocol["scorer"],
        protocol_sha256=digest(SEARCH/"protocol.json"),manifest_sha256=digest(SEARCH/"search200.json"),
        execution_sha256=digest(SEARCH/"search/execution.json"),fit_sha256=digest(FIT/"completion.json"),
        checkpoint_sha256=digest(FIT/"weights.safetensors"),search_implementation_sha256=digest(SEARCH/"implementation.json"),
        sources={str(p.relative_to(ROOT)):digest(p) for p in (Path(__file__).resolve(),
            Path(__file__).with_name("pixart_text_kv_mask.py").resolve(),Path(__file__).with_name("pixart_text_kv_learning_curve.py").resolve(),
            ROOT/"scripts/search_fid_features.py",ROOT/"src/blackwell_quant/quantizer.py",ROOT/"src/blackwell_quant/artifacts.py")})
    path=OUT/"design.json"
    if path.exists():
        if read(path)["design"]!=design:
            raise ValueError("Immutable association design differs")
    else:
        no_outcomes()
        record(path,dict(registered_utc=datetime.now(timezone.utc).isoformat(),design=design),immutable=True)


def local_reductions(rows,pairs,emb,fit):
    dest=OUT/"local200.json"
    plan_sha=digest(OUT/"design.json")
    if dest.exists():
        cached=read(dest)
        if cached["design_sha256"]!=plan_sha or cached["ids"]!=[r["id"] for r in rows]:
            raise ValueError("Frozen local association rows differ")
        return cached
    no_outcomes()
    model=ROOT/"artifacts/models/pixart/transformer/diffusion_pytorch_model.safetensors"
    if digest(model)!=fit["teacher_sha256"]:
        raise ValueError("Teacher checkpoint mismatch")
    packed=captions(rows,model,dict(embedding_hashes=emb,encoder_sha256=fit["encoder_sha256"]))
    layer={}
    with safe_open(model,framework="pt") as f:
        for name in KV:
            cap={k:f.get_tensor(name+"."+k).bfloat16() for k in ("weight","bias")}
            native=expand_state(load(STATE/(name+".pt")))
            old,new=pairs[name]
            if not torch.equal(old,native["up"].bfloat16()):
                raise ValueError("Calibrated SVD32 weight differs from original native up")
            outputs=test_curve(packed,cap,native,{"base":old.float(),"new":new.float()})
            layer[name]={k:outputs[k][:,1].tolist() for k in outputs}
    means={}
    for arm,role in TASKS.items():
        mats=[r for k,r in layer.items() if k.endswith("to_"+role)]
        a=np.mean([r["base"] for r in mats],axis=0)
        b=np.mean([r["new"] for r in mats],axis=0)
        means[arm]=dict(base=a.tolist(),updated=b.tolist(),gain=(a-b).tolist())
    no_outcomes()
    result=dict(frozen_utc=datetime.now(timezone.utc).isoformat(),design_sha256=plan_sha,ids=[r["id"] for r in rows],
        ordered_embedding_hashes_sha256=objhash(list(emb.values())),positive_token_counts=[p for _,p in packed[-1]],
        source_kind="CPU decoded NVFP4 and BF16 rounding proxy using the frozen physical logical up matrices, not a CUDA replay.",
        per_arm=means,per_layer_positive_mse=layer)
    record(dest,result,immutable=True)
    return result


def primary(xs,ys,rows):
    groups=[np.flatnonzero([r["category"]==cat for r in rows]) for cat in sorted({r["category"] for r in rows})]
    def normalized_ranks(x):
        a=rankdata(x)
        return (a-a.mean())/np.linalg.norm(a-a.mean())
    if any(len(np.unique(z))<2 or not np.isfinite(z).all() for z in [*xs.values(),*ys.values()]):
        raise ValueError("Constant or nonfinite correlation inputs")
    xr,yr=[np.stack([normalized_ranks(d[k]) for k in TASKS]) for d in (xs,ys)]
    rho=(xr*yr).sum(1)
    if not np.allclose(rho,[spearmanr(xs[k],ys[k]).statistic for k in TASKS],atol=1e-13,rtol=0):
        raise ValueError("Rank correlation differs from SciPy")
    counts=np.zeros(2,dtype=int)
    rng=np.random.default_rng(SEED)
    for _ in range(N_PERM):
        index=np.arange(len(rows))
        for group in groups:
            index[group]=rng.permutation(group)
        counts+=(xr[:,index]*yr).sum(1)>=rho-1e-14
    p=(1+counts)/(1+N_PERM)
    order=np.argsort(p)
    corrected=np.empty_like(p)
    corrected[order]=np.minimum(1,np.maximum.accumulate(p[order]*[2,1]))
    return {k:dict(spearman=float(rho[i]),positive_direction_permutation_p=float(p[i]),holm_two_tests=float(corrected[i]))
            for i,k in enumerate(TASKS)}


def evaluate(rows,physical,protocol,local):
    path=SEARCH/"selection.json"
    if not path.is_file():
        raise FileNotFoundError("Five-point native search selection is still pending")
    run=digest(SEARCH/"search/execution.json")
    execution=read(SEARCH/"search/execution.json")
    banks,report=measure(SEARCH/"search",rows,execution["arms"],run,protocol["scorer"],deployment=None)
    if choice(report,execution["aliases"],physical)!=read(path):
        raise ValueError("Recomputed image receipt, feature identity, FID, or winner differs")
    n=len(rows)
    all_ids=np.arange(n)
    xs={k:np.array(local["per_arm"][k]["gain"]) for k in TASKS}
    ys={k:np.empty(n) for k in TASKS}
    full={k:report["scores"][BASE]["fid"]-report["scores"][k]["fid"] for k in TASKS}
    ref=banks["reference"]
    for i in range(n):
        keep=all_ids!=i
        real=ref[keep]
        base=fid_terms(banks[BASE][keep],real)["fid"]
        for k in TASKS:
            deleted=base-fid_terms(banks[k][keep],real)["fid"]
            ys[k][i]=n*full[k]-(n-1)*deleted
    result=dict(design_sha256=digest(OUT/"design.json"),local_sha256=digest(OUT/"local200.json"),
        selection_sha256=digest(path),features_sha256=report["feature_sha256"],tests=primary(xs,ys,rows),
        local_mse_mean_reduction={k:float(np.mean(x)) for k,x in xs.items()},actual_full_fid_reduction=full,
        n=n,rows=[dict(id=r["id"],category=r["category"],local_mse_gain={k:float(xs[k][i]) for k in TASKS},
           fid_pseudovalue={k:float(ys[k][i]) for k in TASKS}) for i,r in enumerate(rows)])
    record(OUT/"result.json",result,immutable=True)
    print(result["tests"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","evaluate"))
    args=parser.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    rows,pairs,physical,emb,protocol,fit=inputs()
    register(physical,protocol,fit)
    local=local_reductions(rows,pairs,emb,fit)
    if args.stage=="evaluate":
        evaluate(rows,physical,protocol,local)
    else:
        print("Frozen local reductions for",len(rows),"search prompts",flush=True)
