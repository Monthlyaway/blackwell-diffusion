"""Freeze two actual NVFP4 gain choices by class-balanced and ordinary fixed-real FID."""
from collections import Counter
from datetime import datetime, timezone
import fcntl
from pathlib import Path

import numpy as np

import flux_dev_category_fid as category
import gain_real_reference as prior
from pixart_poll_winner import store_result
from pixart_trajectory_metric import training_reference
from search_flux_gains import save

OUT=prior.ROOT/"results/reports/category_weighted_gain_transfer"
MODEL_ROOT=prior.ROOT/"results"
MODELS=("sana","flux")
SANA_PLAN=MODEL_ROOT/"sana/radius_supervisor_verification2000_v1/protocol.json"
FLUX_CHOICE=MODEL_ROOT/"flux/extended_supervisor_holdout/selection.json"
VERIFY=MODEL_ROOT/"fid_protocol/verification2000.json"
CONFIRM=prior.SEARCH.parent/"search_confirm256.json"
read,digest=prior.read,prior.digest


def bindings(paths):
    return {str(p.relative_to(prior.ROOT)):digest(p) for p in paths}


def coverage(model):
    if model=="sana":
        p=read(SANA_PLAN)
        return {r:a["gains"] for r,k in p["roles"].items() if (a:=p["configurations"][k])["source"]=="svd"}
    return read(FLUX_CHOICE)["roles"]


def outcomes_started():
    folders=[MODEL_ROOT/name for name in ("sana/radius_supervisor_verification2000_v1","sana/stable_search400",
                                         "flux/extended_supervisor_holdout","flux/prospective_supervisors_v1")]
    for folder in folders:
        if (folder/("verification.json" if folder.name=="stable_search400" else "confirmation.json")).is_file():
            return True
        if any("verification2000" in str(p.relative_to(folder)) or folder==SANA_PLAN.parent for p in folder.rglob("fid.json")):
            return True
    return False


def choose(scores,policy):
    return min(scores,key=lambda s:s[policy])["gains"]


def fit_model(model,real,weights,old):
    banks,paired_real,matched,sources=prior.inputs(model)
    expected=prior.sana.POINTS if model=="sana" else prior.POINTS
    if tuple(banks)!=tuple(expected) or len(expected)!=5 or tuple(expected[0])!=prior.BASE:
        raise ValueError("Expected the original ordered five native gain settings")
    archive=old["results"][model]
    if archive["source_sha256"]!=sources or archive["points"]!=[list(g) for g in expected]:
        raise ValueError("First-round feature archives differ from the fixed-real benchmark")
    scores=[]
    for gains,matrix in banks.items():
        if matrix.shape!=(128,2048) or abs(prior.fid_terms(matrix,paired_real)["fid"]-matched[gains])>1e-7:
            raise ValueError("Incorrect search panel or native feature cache")
        a=prior.fid_terms(matrix,real)
        b=category.weighted_fid(matrix,real,weights)
        scores.append(dict(gains=list(gains),ordinary=a["fid"],balanced=b["fid"],ordinary_mean=a["mean_squared_distance"],
                           balanced_mean=b["mean_squared_distance"],matched=matched[gains]))
    deltas=[s["ordinary"]-scores[0]["ordinary"] for s in scores]
    winners={k:choose(scores,k) for k in ("ordinary","balanced")}
    if max(abs(x-y) for x,y in zip(deltas,archive["full_reference_delta"],strict=True))>1e-6 or winners["ordinary"]!=archive["fresh_reference_winner"]:
        raise ValueError("Ordinary fixed-real FID differs from its archived candidate comparison")
    roles=coverage(model)
    return dict(scores=scores,gains=winners,n=128,real_n=2500,n_new_images=0,configuration_sources=sources,
                verification_roles=roles,selected_verification_roles={p:[k for k,v in roles.items() if v==g] for p,g in winners.items()})


def selection():
    path=OUT/"selection.json"
    if not path.is_file() and outcomes_started():
        raise ValueError("Freeze both gain selections before either FID2000 outcome")
    cat=category.OUT/"protocol.json"
    protocol=read(cat)["plan"]
    f=Path(category.__file__).resolve()
    if protocol["source"][str(f.relative_to(prior.ROOT))]!=digest(f):
        raise ValueError("Changed generated-category weighting code")
    manifest=prior.REAL/"manifest.json"
    rows=read(prior.SEARCH)
    labels=[r["category"] for r in rows]
    real_rows=read(manifest)
    real=training_reference(rows+read(CONFIRM)+read(VERIFY))
    counts=dict(Counter(r["category"] for r in real_rows))
    weights=category.category_weights(labels,counts)
    ordinary=prior.OUT/"selectors.json"
    old=read(ordinary)
    if (len(rows)!=128 or len(real)!=2500 or counts!=protocol["target_counts"] or set(counts.values())!={250}
            or old["training_real_sha256"]!=digest(prior.CACHE) or old["source_sha256"]!=digest(Path(prior.__file__))):
        raise ValueError("Changed training prompts, category target or fixed 2,500-reference features")
    files=[Path(__file__).resolve(),Path(prior.__file__).resolve(),f,cat,ordinary,prior.SEARCH,CONFIRM,VERIFY,manifest,
           prior.REAL/"real_fit2500.json",SANA_PLAN,FLUX_CHOICE,FLUX_CHOICE.parent/"design.json",
           MODEL_ROOT/"flux/prospective_supervisors_v1/protocol.json",MODEL_ROOT/"sana/stable_search400/design.json",
           MODEL_ROOT/"reports/category_weighted_rank_replay/result.json"]
    for name,h in read(FLUX_CHOICE)["input_sha256"].items():
        if digest(prior.ROOT/name)!=h:
            raise ValueError("Changed pre-existing FLUX FID2000 role registration")
    models={m:fit_model(m,real,weights,old) for m in MODELS}
    result=dict(scope="Training-only choice frozen together for SANA-1.6B and FLUX.1-schnell, after historical replay and existing FID256 development, before FID2000.",
                method="Five original native gain settings per model. Minimize exact FID against the fixed 2500 authentic real features, with equal generated category mass versus empirical mass. Original first-round order breaks ties.",
                primary="Per model on the untouched registered 2000 rows compare ordinary deployment FID of the category-weighted pick minus the unweighted fixed-real pick. Identical weights use the same physical timing and quality. Missing gains get no claimed FID2000.",
                target_counts=counts,generated_counts=dict(Counter(labels)),effective_n=float(1/(weights@weights)),
                real_feature_sha256=digest(prior.CACHE),sources=bindings(files),models=models,n_new_images=0,
                frozen_utc=read(path)["frozen_utc"] if path.is_file() else datetime.now(timezone.utc).isoformat())
    if not path.is_file() and outcomes_started():
        raise ValueError("A held-out outcome appeared while freezing the shared choice")
    store_result(path,result)
    return read(path)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/".selection.lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=selection()
    for m,q in result["models"].items():
        print(m,q["gains"],q["selected_verification_roles"])


if __name__=="__main__":
    main()
