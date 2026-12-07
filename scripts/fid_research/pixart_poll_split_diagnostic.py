"""Conditional split-half stability of the observed native PixArt K/V FID40 poll."""
from pathlib import Path

import numpy as np

from flux_direction_stability import category_splits, quantiles
import pixart_gain_fid_context as source
from reference_bank_fid import FixedRealBank
from search_fid_features import digest, fid_terms

POLL = source.BASE/"trajectory_poll_winner_v1"
OUT = POLL/"split_diagnostic"
ARMS = ("grid_center",*source.PROBES)
SEED = 2026120740


def slopes(scores,h):
    s = np.asarray(scores)
    return np.stack(((s[...,2]-s[...,1])/(2*h),(s[...,4]-s[...,3])/(2*h)),axis=-1)


def stats(x):
    x = np.asarray(x)
    return dict(n=int(x.size),mean=float(x.mean()),q05_q50_q95=np.quantile(x,[.05,.5,.95]).tolist(),
                minimum=float(x.min()),maximum=float(x.max()),fraction_positive=float((x>0).mean()),
                fraction_zero=float((x==0).mean())) if x.size else dict(n=0)


def summary(scores,full,h):
    s = np.asarray(scores)
    best = s.argmin(axis=2)
    fitted,other = s.reshape(-1,len(ARMS)),s[:,::-1].reshape(-1,len(ARMS))
    selected = best.ravel()
    i = np.arange(len(fitted))
    # Positive gain means the queried arm improved on center; preserve actual negative gains on the other half.
    gain = other[:,0]-other[i,selected]
    fit_gain = fitted[:,0]-fitted[i,selected]
    full_winner = int(np.argmin(full))
    direction = slopes(s,h)
    full_direction = slopes(full,h)
    norms = np.linalg.norm(direction[:,0],axis=1)*np.linalg.norm(direction[:,1],axis=1)
    valid = norms>0
    cos = np.clip(np.einsum('ij,ij->i',direction[valid,0],direction[valid,1])/norms[valid],-1,1)
    axis = {}
    for j,name in enumerate(("K","V")):
        a = direction[:,:,j]
        axis[name] = dict(same_sign_between_two_halves=float(np.mean(np.sign(a[:,0])==np.sign(a[:,1]))),
                          sign_agreement_with_full=float((np.sign(a)==np.sign(full_direction[j])).mean()),
                          half_slope=stats(a.ravel()))
    arms = {}
    for j,arm in enumerate(ARMS):
        mask=selected==j
        arms[arm]=dict(n_selected_half=int(mask.sum()),half_gain_vs_center=stats(fitted[:,0]-fitted[:,j]),
                       complement_gain_when_selected=stats(gain[mask]))
    return dict(complementary_direction=dict(cosine=stats(cos),undefined_pairs=int(sum(~valid)),axes=axis),
                full_winner=ARMS[full_winner],full_gain=float(full[0]-full[full_winner]),
                complementary_halves_same_winner_fraction=float(np.mean(best[:,0]==best[:,1])),
                both_halves_choose_full_winner_fraction=float(np.mean(np.all(best==full_winner,axis=1))),
                half_winner_fit_gain=stats(fit_gain),half_winner_complement_gain=stats(gain),
                half_winner_complement_regret_to_best=stats(other[i,selected]-other.min(1)),arm=arms)


def run():
    spec,rows,_ = source.register()
    center,probes,physical = source.physical_banks(spec,rows)
    real=source.training_reference(rows)
    poll=source.read(POLL/"fit.json")
    if (poll["peer_fit"]!=digest(source.PHYSICAL/"fit/completion.json") or source.array_sha(real)!=physical["real_features"]
            or poll["center_reference_features"]!=physical["real_features"]
            or poll["endpoint_feature_archives"]!=physical["endpoint_archives"] or len(rows)!=40):
        raise ValueError("Original poll fit or fixed real features changed")
    mats=[center,*(probes[p] for p in source.PROBES)]
    metric=[FixedRealBank(x,real) for x in mats]
    def scores(indices):
        return np.asarray([m.terms(indices)["fid"] for m in metric])
    all_rows=np.arange(len(rows))
    full=scores(all_rows)
    full_err=np.max(np.abs(full-np.array([poll["scores"][arm] for arm in ARMS])))
    if full_err>1e-7 or ARMS[int(np.argmin(full))]!=poll["winner"]:
        raise ValueError("Full fixed-real Gram FID differs from original physical poll")
    categories=np.array([r["category"] for r in rows])
    labels,counts=np.unique(categories,return_counts=True)
    if len(labels)!=10 or not np.all(counts==4):
        raise ValueError("Need four prompts per MJHQ category")
    splits=list(category_splits(categories,512,SEED))
    split_scores=[]
    checks=[]
    for number,(a,b) in enumerate(splits):
        if not np.array_equal(np.sort(np.r_[a,b]),all_rows) or any((categories[a]==k).sum()!=2 for k in labels):
            raise ValueError("Invalid stratified complementary split")
        pair=np.stack([scores(a),scores(b)])
        if number in (0,127,511):
            for side,ix in enumerate((a,b)):
                exact=[fid_terms(x[ix],real)["fid"] for x in mats]
                checks.append(float(np.max(np.abs(pair[side]-exact))))
        split_scores.append(pair)
    if max(checks)>1e-7:
        raise ValueError("Direct nuclear-norm FID differs on at least one subset")
    loo=np.stack([scores(np.delete(all_rows,j)) for j in all_rows])
    gains=loo[:,0,None]-loo
    loo_winner=loo.argmin(1)
    leave_one={}
    for k,name in enumerate(ARMS):
        delta=gains[:,k]-(full[0]-full[k])
        largest=int(np.argmax(np.abs(delta)))
        leave_one[name]=dict(gain_vs_center=stats(gains[:,k]),wins=int((loo_winner==k).sum()),
             largest_abs_change_in_gain=float(abs(delta[largest])),largest_change_row_id=rows[largest]["id"] if delta.any() else None)
    path=OUT/"splits.json"
    source.record(path,dict(arm_order=list(ARMS),rows=[r["id"] for r in rows],seed=SEED,
                      draws=[dict(left=a.tolist(),scores=p.tolist()) for (a,_),p in zip(splits,split_scores,strict=True)],
                      leave_one_row_out_scores=loo.tolist()),immutable=True)
    result=dict(descriptive=True,scope="Post-fit. Same 40 prompts, five observed native generations per prompt and fixed 2500 real rows. "
                "512 deterministic stratified complementary partitions, exactly two of four prompts per class on each side. Score each half anew "
                "as FID20 against full real2500. Select smallest arm in original center-first order. Both directions tested. Positive gain "
                "means center FID minus queried arm FID. Repeated partitions share rows; quantiles are not intervals for new prompts.",
                seed=SEED, arm_order=list(ARMS),tie_rule="first minimum of arm_order",source_file=digest(Path(__file__)),
                source_data_loader=digest(Path(source.__file__)),solver=digest(Path(__file__).with_name("reference_bank_fid.py")),
                splits=digest(path),poll=digest(POLL/"fit.json"),real_features=physical["real_features"],
                full_fid=dict(zip(ARMS,full.tolist(),strict=True)),full_physical_slope=slopes(full,spec["h"]).tolist(),
                full_score_max_abs_error=float(full_err),subset_fid_max_abs_error=max(checks),subset_fid_verified_banks=30,
                leave_one_prompt=leave_one,**summary(split_scores,full,spec["h"]))
    source.record(OUT/"result.json",result,immutable=True)
    return result


if __name__=="__main__":
    res=run()
    print("full winner",res["full_winner"],"full gain",res["full_gain"],"half-winner gain on opposite prompts",res["half_winner_complement_gain"],
          "direction",res["complementary_direction"])
