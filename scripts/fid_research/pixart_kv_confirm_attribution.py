"""Prospective association between local K/V correction and FID800 feature-path attribution."""
import argparse
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
import torch
from safetensors import safe_open

from pixart_kv_prompt_fid import FIT,SEARCH,cache_path,candidate_weights,read,load_calibration
from pixart_last_step_fit import CONFIG,STATE
from pixart_last_step_paired2000 import objhash
from pixart_terminal_gradient import digest,record
from blackwell_quant.runtime import ROOT
from pixart_text_kv_learning_curve import captions,test_curve
from pixart_text_kv_mask import expand_state,load
from search_fid_features import fid_terms

OUT=SEARCH.parent/"masked_kv_confirm800_attribution_v1"
PAN=SEARCH/"confirm"
TOL=1e-5
N_PERM=9999
SEED=117091


def scored():
    return (SEARCH/"completion.json").exists() or (SEARCH/"confirmation.json").exists() or (PAN/"features").exists()


def now():
    return datetime.now(timezone.utc).isoformat()


def register():
    selection=read(SEARCH/"selection.json")
    execution=read(PAN/"execution.json")
    rows=read(SEARCH/"confirm800.json")
    spec=read(SEARCH/"protocol.json")
    if (selection["selected"]!="half_keys_values" or selection["gains"]!=[.5,.5] or execution["selection_sha256"]!=digest(SEARCH/"selection.json")
            or len(rows)!=800 or spec["confirm_manifest_sha256"]!=digest(SEARCH/"confirm800.json")
            or execution["manifest_sha256"]!=spec["confirm_manifest_sha256"] or execution["reference_sha256"]!=spec["confirm_reference_ordered_sha256"]):
        raise ValueError("Changed frozen winner or independent confirmation panel")
    plan=dict(parent_protocol=digest(SEARCH/"protocol.json"),selection=digest(SEARCH/"selection.json"),execution=digest(PAN/"execution.json"),
        manifest=spec["confirm_manifest_sha256"],ordered_ids_sha256=objhash([r["id"] for r in rows]),physical=selection["physical_sha256"],
        local="Frozen BF16 half-up and SVD32, CPU decoded math from previous validated projection implementation. "
              "For each prompt and K,V separately average MSE versus BF16 teacher, with equal weight to 28 layers and uniform "
              "weights on valid positive-branch tokens/channels per layer. X is one half the sum across families of "
              "(baseline_MSE - half_MSE)/baseline_MSE, retaining each prompt separately.",
        response="For the single frozen half-K/V vs original SVD32 contrast integrate the gradient of empirical FID800 "
                 "along the linear interpolation of the two observed full generated feature matrices, with the matched 800 "
                 "real features held fixed. Start at candidate, end at SVD32. Y_i = row displacement times its integrated "
                 "feature gradient, summed over 2048 dimensions. Positive X and Y mean improvement. This is a feature "
                 "path allocation, not a denoising path or an individual-image FID.",
        integration="Gauss-Legendre orders 8 and 16. Adaptively bisect intervals with insufficient endpoint-sum accuracy "
                    "or insufficient convergence between orders. On each interval compare integrated sum to the actual "
                    "empirical FID endpoint difference. Require final sum to match actual global FID difference within "
                    "1e-5 absolute FID units. Record signed reconstruction error, convergence, and nodes. No residual redistribution.",
        primary="Within each of ten categories rank 80 prompts by X and by Y with average ranks. Correlate pooled ranks "
                "centered within each category. This is a category-stratified Spearman statistic. One-sided positive "
                "direction test against 9999 within-category permutations of X ranks, using seed 117091. One primary test. "
                "Report K and V component correlations descriptively. Fixed native trajectories may differ between reruns.",
        source_config=digest(CONFIG),checkpoint=digest(FIT/"weights.safetensors"),native_fit=digest(FIT/"completion.json"),
        local_sources={p.name:digest(p) for p in (Path(__file__).with_name("pixart_text_kv_learning_curve.py"),
                                                      Path(__file__).with_name("pixart_text_kv_mask.py"))})
    path=OUT/"protocol.json"
    if not path.exists():
        record(path,dict(design=plan,registered_utc=now(),before_features_and_scores=not scored(),
                         completed_generation_receipts=len(list((PAN/"rows").glob("*.json")))),immutable=True)
    elif read(path)["design"]!=plan:
        raise ValueError("Changed registered analysis")
    return rows,spec


def local(rows,spec):
    path=OUT/"local800.json"
    proto=digest(OUT/"protocol.json")
    if path.exists():
        if read(path)["protocol"]!=proto or read(path)["ids"]!=[r["id"] for r in rows]:
            raise ValueError("Different local error bank")
        return read(path)
    started=now()
    execution=read(PAN/"execution.json")
    fit=read(FIT/"protocol.json")
    packed=load_calibration()
    _,aliases,physical=candidate_weights({k:x[0] for k,x in packed.items()},{k:x[1] for k,x in packed.items()})
    if aliases!=execution["aliases"] or physical!=execution["packed_weights"] or execution["fit_sha256"]!=digest(FIT/"completion.json"):
        raise ValueError("Confirmation does not use these physical weights")
    emb={r["id"]:digest(cache_path(r)) for r in rows}
    if objhash(list(emb.values()))!=execution["embeddings_sha256"]:
        raise ValueError("Confirmation embedding bytes differ")
    model=ROOT/"artifacts/models/pixart/transformer/diffusion_pytorch_model.safetensors"
    if digest(model)!=fit["teacher_sha256"]:
        raise ValueError("BF16 teacher differs")
    text=captions(rows,model,dict(embedding_hashes=emb,encoder_sha256=fit["encoder_sha256"]))
    sums={k:np.zeros((2,len(rows))) for k in ("k","v")}
    with safe_open(model,framework="pt") as f:
        for name,(a,b) in packed.items():
            fp=STATE/(name+".pt")
            if digest(fp)!=fit["state_layer_hashes"][name]:
                raise ValueError("Changed original packed projection")
            s=expand_state(load(fp))
            if not torch.equal(a,s["up"].bfloat16()) or not name.endswith(("to_k","to_v")):
                raise ValueError("Wrong original up")
            half=(a.double()+.5*(b.double()-a.double())).bfloat16()
            cap={k:f.get_tensor(name+"."+k).bfloat16() for k in ("weight","bias")}
            vals=test_curve(text,cap,s,dict(base=a.float(),half=half.float()))
            sums[name[-1]]+=np.stack([vals[k][:,1] for k in ("base","half")])/28
    stats={}
    for k,(base,half) in sums.items():
        if not np.all(base>0) or not np.isfinite([base,half]).all():
            raise ValueError("Invalid per-prompt MSE")
        stats[k]=dict(base=base.tolist(),half=half.tolist(),fractional_gain=((base-half)/base).tolist())
    outcome=dict(protocol=proto,started_utc=started,finished_utc=now(),before_features_and_scores=not scored(),
        ids=[r["id"] for r in rows],legal_token_counts=[p for _,p in text[-1]],embeddings=execution["embeddings_sha256"],
        family=stats,composite=((np.array(stats["k"]["fractional_gain"])+stats["v"]["fractional_gain"])/2).tolist())
    record(path,outcome,immutable=True)
    return outcome


class PathFID:
    """Exact input-row directional derivatives on a linear empirical-feature path."""
    def __init__(self,start,end,real):
        a,b,r=[np.asarray(m,dtype=np.float64) for m in (start,end,real)]
        if a.shape!=b.shape or r.shape!=a.shape or a.ndim!=2 or len(a)<2 or not all(np.isfinite(z).all() for z in (a,b,r)):
            raise ValueError("Expected three matching finite feature panels")
        n=len(a)
        d=b-a
        mx,md,mr=[z.mean(0) for z in (a,d,r)]
        ac,dc,rc=a-mx,d-md,r-mr
        gap=mx-mr
        self.c0=(ac@rc.T)/(n-1)
        self.cd=(dc@rc.T)/(n-1)
        self.poly=[float(gap@gap+(np.vdot(ac,ac)+np.vdot(rc,rc))/(n-1)),
                   float(2*gap@md+2*np.vdot(ac,dc)/(n-1)),float(md@md+np.vdot(dc,dc)/(n-1))]
        self.const=(2/n)*(d@gap)+(2/(n-1))*np.einsum("ij,ij->i",d,ac)
        self.slope=(2/n)*(d@md)+(2/(n-1))*np.einsum("ij,ij->i",d,dc)
        self.rproj=(2/(n-1))*(d@rc.T)
        self.cut=np.finfo(np.float64).eps*max(a.shape)*np.sqrt(np.vdot(rc,rc))/(n-1)
        self.xnorm=[float(np.vdot(ac,ac)),float(2*np.vdot(ac,dc)),float(np.vdot(dc,dc))]
        self.n=n
        self.fid_cache={}
        self.nodes=0

    def value(self,t):
        if t not in self.fid_cache:
            cross=np.linalg.svd(self.c0+t*self.cd,compute_uv=False).sum()
            self.fid_cache[t]=float(self.poly[0]+t*(self.poly[1]+t*self.poly[2])-2*cross)
        return self.fid_cache[t]

    def derivative(self,t):
        u,s,vh=np.linalg.svd(self.c0+t*self.cd,full_matrices=False)
        keep=s>self.cut*np.sqrt(max(0.,self.xnorm[0]+t*(self.xnorm[1]+t*self.xnorm[2])))
        # Polar is the nuclear-norm subgradient on the nonzero singular subspace.
        # Apply the generated-row centering transpose explicitly.
        polar=u[:,keep]@vh[keep]
        polar-=polar.mean(0)
        self.nodes+=1
        return self.const+t*self.slope-np.einsum("ij,ij->i",self.rproj,polar)

    def interval(self,a,b):
        quads=[]
        for order in (8,16):
            nodes,weights=np.polynomial.legendre.leggauss(order)
            outputs=[self.derivative((a+b)/2+(b-a)/2*t) for t in nodes]
            quads.append((b-a)/2*(weights@outputs))
        rows=quads[1]
        return a,b,rows,abs(float(rows.sum())-(self.value(b)-self.value(a))),float(np.abs(rows-quads[0]).sum())


def integrate(start,end,real):
    path=PathFID(start,end,real)
    exact=fid_terms(end,real)["fid"]-fid_terms(start,real)["fid"]
    if abs(exact-(path.value(1.)-path.value(0.)))>1e-8:
        raise ArithmeticError("Path endpoints differ from standard empirical FID")
    if np.array_equal(start,end):
        return np.zeros(len(start)),dict(exact=exact,reconstruction_error=0.,nodes=0,intervals=0,estimated_row_l1_change=0.)
    segments=[path.interval(0.,1.)]
    while True:
        vector=sum((s[2] for s in segments),np.zeros(len(start),dtype=np.float64))
        total=sum(s[3] for s in segments)
        rowerr=sum(s[4] for s in segments)
        rowtol=max(.0002,1.e-5*np.abs(vector).sum())
        if total<=TOL and abs(vector.sum()-exact)<=TOL and rowerr<=rowtol:
            return vector,dict(exact=exact,reconstruction_error=float(vector.sum()-exact),nodes=path.nodes,
                intervals=len(segments),estimated_row_l1_change=rowerr,row_l1_tolerance=rowtol,
                sum_absolute_local_reconstruction_errors=total,attribution_l1=float(np.abs(vector).sum()))
        if len(segments)>=256:
            raise ArithmeticError(f"Adaptive integration unresolved; interval sum error {total} and row L1 change {rowerr}")
        j=int(np.argmax([max(s[3]/TOL,s[4]/rowtol) for s in segments]))
        a,b=segments.pop(j)[:2]
        mid=(a+b)/2
        segments.extend([path.interval(a,mid),path.interval(mid,b)])
        if len(segments)%8==0:
            print("CDF feature-path quadrature",len(segments),"intervals",path.nodes,"nodes",flush=True)


def ranks(x,groups):
    ranks=np.zeros(len(x),dtype=np.float64)
    for g in groups:
        v=rankdata(np.asarray(x)[g])
        ranks[g]=v-v.mean()
    scale=np.linalg.norm(ranks)
    if not np.isfinite(scale) or scale==0:
        raise ValueError("Undefined category-stratified rank correlation")
    return ranks/scale


def evaluate(rows,spec,data):
    # The feature files are first accessed after the independent quantitative measurement receipt.
    import pixart_kv_fid_search as grid
    cert_path=SEARCH/"completion.json"
    if not cert_path.is_file():
        raise FileNotFoundError("Independent ordinary FID800 completion receipt pending")
    cert=read(cert_path)
    report=read(SEARCH/"confirmation.json")
    execution=read(PAN/"execution.json")
    if (cert["n"]!=800 or cert["status"]!="measured" or cert["confirmation_sha256"]!=digest(SEARCH/"confirmation.json")
            or cert["selection_sha256"]!=digest(SEARCH/"selection.json") or cert["run"]!=digest(PAN/"execution.json")
            or cert["run"]!=report["run"] or report["roles"]["fid"]!="half_keys_values" or report["roles"][grid.BASE]!=grid.BASE):
        raise ValueError("Wrong FID800 endpoints or confirmation identity")
    banks,verified=grid.measure(PAN,rows,execution["arms"],cert["run"],spec["scorer"],deployment=None)
    if any(verified[k]!=report[k] for k in ("run","n","feature_sha256","order_sha256","ordered_receipts_sha256")):
        raise ValueError("Changed actual image/feature provenance")
    a,b=report["roles"]["fid"],grid.BASE
    observed=report["scores"][b]["fid"]-report["scores"][a]["fid"]
    gains,diagnostic=integrate(banks[a],banks[b],banks["reference"])
    if abs(gains.sum()-observed)>TOL:
        raise ArithmeticError("Feature attribution failed to reproduce the actual verified FID800 improvement")
    strata=[np.flatnonzero([z["category"]==c for z in rows]) for c in sorted({z["category"] for z in rows})]
    if len(strata)!=10 or any(len(g)!=80 for g in strata):
        raise ValueError("Independent panel is not category balanced")
    y=ranks(gains,strata)
    x=ranks(data["composite"],strata)
    rho=float(x@y)
    rng=np.random.default_rng(SEED)
    count=0
    for _ in range(N_PERM):
        ix=np.arange(len(x))
        for g in strata:
            ix[g]=rng.permutation(g)
        count+=float(x[ix]@y)>=rho-1e-14
    result=dict(protocol_sha256=digest(OUT/"protocol.json"),source_sha256=digest(Path(__file__)),
        local_sha256=digest(OUT/"local800.json"),completion_sha256=digest(cert_path),
        feature_sha256=report["feature_sha256"],registration_before_scoring=read(OUT/"protocol.json")["before_features_and_scores"],
        local_complete_before_scoring=data["before_features_and_scores"],endpoint_fid={k:report["scores"][k]["fid"] for k in (a,b)},
        primary=dict(stratified_spearman=rho,one_sided_permutation_p=(1+count)/(1+N_PERM),seed=SEED,permutations=N_PERM),
        descriptive_family_correlations={k:float(ranks(data["family"][k]["fractional_gain"],strata)@y) for k in ("k","v")},
        quadrature=diagnostic,observed_fid_improvement=observed,attribution_sum=float(gains.sum()),rows=[
            dict(id=r["id"],category=r["category"],local_fractional_improvement=data["composite"][i],
                 fid_improvement_attribution=float(gains[i])) for i,r in enumerate(rows)])
    record(OUT/"result.json",result,immutable=True)
    print(result["primary"],diagnostic,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("register","prepare","evaluate"))
    args=p.parse_args()
    torch.set_num_threads(3)
    rows,spec=register()
    if args.stage!="register":
        data=local(rows,spec)
        if args.stage=="evaluate":
            evaluate(rows,spec,data)
