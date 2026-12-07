"""Continue the winning native K/V poll direction as long as actual FID40 decreases."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import fcntl
from pathlib import Path
import time

import numpy as np
import torch

import pixart_gain_finite_difference as fd
import pixart_gain_fid_context as data
import pixart_poll_winner as poll
import pixart_trajectory_gain as parent
import pixart_kv_fid_search as grid
from compare_flux_supervisors import read_feature
from pixart_last_step_fit import read, sha_tensor
from pixart_last_step_paired2000 import objhash, groups, paired_estimates
from pixart_terminal_gradient import digest, record, save_tensors, load_tensors
from pixart_trajectory_panel import load
from search_fid_features import fid_terms

OUT = parent.OUT.parent/"trajectory_physical_line_v1"
CENTER, PRIOR, LINE, FD = parent.CENTER,"prior_poll","physical_line","finite_difference"
ELIGIBLE=(CENTER,PRIOR,LINE)
EVAL_ROLES=(*ELIGIBLE,FD)
MAX_PROPOSALS=4


def register(spec):
    checked=read(poll.OUT/"fit.json")
    if checked["winner"]!=poll.policy_winner(checked["scores"]) or checked["peer_fit"]!=digest(fd.OUT/"fit/completion.json"):
        raise ValueError("Changed starting FID40 endpoint")
    design=dict(parent_fit=digest(poll.OUT/"fit.json"),parent_poll=digest(poll.OUT/"protocol.json"),
        original_physical=digest(fd.OUT/"fit/completion.json"),native_config=digest(parent.CONFIG),
        native_source=read(parent.CONFIG)["state_fingerprint"],panels=spec["panels"],scorer=spec["scorer"],real2500=spec["real2500"],
        center=spec["center"],candidate_start=checked["winner"],start_gains=checked["gains"],h=fd.H,bounds=[0.,1.],
        cap=MAX_PROPOSALS,eligible_fid100=list(ELIGIBLE),
        timing_of_design="Designed after the physical FID40 poll and its training-only subset diagnostics. "
            "No new line-search candidates or FID100/FID400 outcomes observed when registering.",
        fit="Start at the unique best previously measured axial endpoint only if strictly lower than center. From that endpoint "
            "continue by the original .125 radius along the same axis and sign. Clip to [0,1]. Accept only a strictly lower real "
            "40-generated/2500-real FID; on first non-improvement measure one midpoint toward rejected trial then stop. "
            "On reaching and accepting a boundary, measure one midpoint toward preceding incumbent then stop. Limit four new gain "
            "proposals after the original endpoint, each one measured at most once per packed hash. A boundary or tied trial that "
            "fails to improve uses the ordinary rejection midpoint. If already at boundary, use midpoint toward original center. "
            "Duration includes physical generation and scoring; previously measured identical physical settings reuse the verified archive. "
            "Save the final static 56 packed BF16 up matrices over the authenticated original native base.",
        search="On the existing fixed-order FID100 query with the same canonical reference, choose first minimum in "
               "[center, prior FID40 poll winner, refined FID40 winner]. Reuse authenticated identical banks. "
               "Also report original FD FID100 winner as an ineligible comparator.",
        confirm="Always evaluate FID100-selected new policy vs the prior FID100 poll policy, common center and published FD policy "
            "on the shared ordinary FID400 rows. Use identical physical banks when available. Reuse verified co-timing only when "
            "all distinct required physical gains were timed together, else 3 warmup and 10 timed ordinary calls per distinct gain.",
        budgets=dict(fit_new_images_max=160,search_new_images_max=100,confirm_new_images_max=400))
    path=OUT/"protocol.json"
    if path.exists():
        if read(path)["design"]!=design:
            raise ValueError("Frozen line-search design changed")
    else:
        if any((p/s/"execution.json").exists() for p in (parent.OUT,fd.OUT,poll.OUT,OUT) for s in ("search","confirm")):
            raise ValueError("Late line-search registration after FID100/400 execution")
        record(path,dict(registered_utc=datetime.now(timezone.utc).isoformat(),design=design),immutable=True)
    return digest(path)


def bind(protocol):
    paths = [Path(__file__),Path(parent.__file__),Path(poll.__file__),Path(fd.__file__),Path(grid.__file__),Path(data.__file__),
             Path(poll.ev.__file__),parent.ROOT/"scripts/search_fid_features.py"]
    path=OUT/"implementation.json"
    record(path,dict(protocol=protocol,source={str(p.resolve().relative_to(parent.ROOT)):digest(p) for p in paths}),immutable=True)
    return digest(path)


def gain_name(point):
    return "line_k%.4f_v%.4f" % tuple(point)


def line_direction(center, start, h):
    delta=np.asarray(start,dtype=float)-np.asarray(center,dtype=float)
    changed=np.flatnonzero(delta)
    if len(changed)!=1 or abs(delta[changed[0]])!=h:
        raise ValueError("Starting improvement must be one observed axial poll step")
    return int(changed[0]),float(delta[changed[0]])


def walk(center,start,loss,initial,measure,h=fd.H):
    """Call measure(gains, index, kind) only for proposals actually reached by observed FID."""
    c=np.asarray(center,dtype=float)
    best=np.asarray(start,dtype=float)
    if (best.shape!=(2,) or c.shape!=(2,) or not np.isfinite([loss,initial]).all()
            or not np.isfinite([c,best]).all() or np.any((best<0)|(best>1)|(c<0)|(c>1))):
        raise ValueError("Invalid physical starting point or FID")
    if initial>=loss:
        return c.tolist(),loss,[],"no strictly improving initial endpoint"
    axis,step=line_direction(c,best,h)
    best_fid=initial
    proposals=[]
    previous=c.copy()
    midpoint=best[axis] in (0.,1.)
    kind="boundary_midpoint" if midpoint else "continue"
    reason="four-proposal limit"
    for idx in range(MAX_PROPOSALS):
        q=best.copy()
        q[axis]=(previous[axis]+best[axis])/2 if midpoint else np.clip(best[axis]+step,0,1)
        if np.array_equal(q,best):
            raise ValueError("Line search generated an empty step")
        score=float(measure(q.tolist(),idx,kind))
        if not np.isfinite(score):
            raise ValueError("Nonfinite FID on a realized proposal")
        take=score<best_fid
        proposals.append(dict(point=q.tolist(),kind=kind,fid=score,prior_incumbent=best.tolist(),
                              prior_incumbent_fid=best_fid,accepted=take))
        if midpoint:
            if take:
                best,best_fid=q,score
            reason=kind+" measured"
            break
        if take:
            previous,best,best_fid=best,q,score
            if best[axis] in (0.,1.):
                midpoint,kind=True,"boundary_midpoint"
        else:
            previous=q
            midpoint,kind=True,"rejection_midpoint"
    return best.tolist(),best_fid,proposals,reason


def reachable(center,start):
    points={parent.BASE:[0.,0.],CENTER:list(center),**fd.probes(center)}
    if list(start)==list(center):
        return points
    axis,step=line_direction(center,start,fd.H)
    x=np.array(start)
    if x[axis] in (0.,1.):
        mid=(np.array(center)+x)/2
        points[gain_name(mid)]=mid.tolist()
    else:
        for _ in range(MAX_PROPOSALS):
            y=x.copy()
            y[axis]=np.clip(x[axis]+step,0,1)
            mid=(x+y)/2
            points[gain_name(y)]=y.tolist()
            points[gain_name(mid)]=mid.tolist()
            if y[axis] in (0.,1.):
                break
            x=y
    return points


def embedding_receipt(rows):
    cache=parent.ROOT/"artifacts/embeddings/pixart"
    return objhash([digest(cache/(parent.encoder_cache_key(r)+".pt")) for r in rows])


def fit(spec,rows,impl):
    t0=time.monotonic()
    source=read(poll.OUT/"fit.json")
    center,probes,metrics=data.physical_banks(read(data.OUT/"design.json"),rows)
    real=data.training_reference(rows)
    if data.array_sha(real)!=source["center_reference_features"]:
        raise ValueError("Training reference feature hash differs from original FID40")
    points=reachable(spec["center"],source["gains"])
    weights,aliases,hashes=parent.packed_weights(points)
    plan=digest(OUT/"protocol.json")
    cached={}
    for key,mat in {CENTER:center,**probes}.items():
        value=fid_terms(mat,real)["fid"]
        if abs(value-source["scores"][key])>1e-7 or hashes[key]!=source["physical"][key]:
            raise ValueError("Original poll could not be reproduced")
        archive=(parent.OUT/"fit_center_features.npz" if key==CENTER else fd.OUT/"fit/features"/(key+".npz"))
        archived=(source["center_feature_archive"] if key==CENTER else source["endpoint_feature_archives"][key])
        if digest(archive)!=archived:
            raise ValueError("Changed original point archive")
        cached[hashes[key]]=dict(fid=source["scores"][key],physical=hashes[key],source="original poll",
            archive=str(archive.relative_to(parent.ROOT)),archive_sha256=archived,features_sha256=data.array_sha(mat))
    original=poll.policy_winner(source["scores"])
    if original!=source["winner"] or source["gains"]!=points[original] or source["winner_physical"]!=hashes[original]:
        raise ValueError("Original poll selection or gain changed")
    folder=OUT/"fit"
    ex=folder/"execution.json"
    record(ex,dict(implementation=impl,protocol=plan,prior=digest(poll.OUT/"fit.json"),physical_source=digest(fd.OUT/"fit/completion.json"),
        manifest=spec["panels"]["fit"]["manifest"],rows=[r["id"] for r in rows],seeds=[r["seed"] for r in rows],
        embeddings=embedding_receipt(rows),real=metrics["real_features"],physical=hashes,available_points=points,
        scorer=spec["scorer"],fixed_down=True),immutable=True)
    run=digest(ex)
    deploy,control,gpu=None,None,None
    queried=[]
    times=[]
    def ensure_runtime():
        nonlocal deploy,control,gpu
        if deploy is None:
            parent.runtime()
            deploy=grid.Deployment(weights,mixed=False)
            control=parent.FixedPixArtDown(deploy.native.transformer)
            gpu=parent.ImageEvaluator(device="cuda",batch_size=8)

    def measure(point,index,kind):
        label=gain_name(point)
        physical=hashes[label]
        if physical in cached:
            queried.append(dict(**cached[physical],reused=True))
            return cached[physical]["fid"]
        start=time.monotonic()
        trial=folder/f"trial_{index:02d}"
        marker=trial/"score.json"
        trial_ex=trial/"execution.json"
        first_started=(read(trial_ex)["first_started_utc"] if trial_ex.exists() else datetime.now(timezone.utc).isoformat())
        record(trial_ex,dict(parent=run,kind=kind,params=point,label=label,physical=physical,first_started_utc=first_started,
                             previous=objhash(queried)),immutable=True)
        identity=digest(trial_ex)
        archive=trial/"features"/(label+".npz")
        if not marker.is_file():
            ensure_runtime()
            # A numerically different point can pack identically to a not-yet-observed point.
            # Use the weight alias for activation and the gain name as the public image label.
            if label!=aliases[label]:
                deploy.weights[label]=deploy.weights[aliases[label]]
            with control.enabled():
                for row in rows:
                    grid.row_images(trial,row,[label],identity,deploy)
        receipts,image_hashes=data.measured_images(trial,rows,identity,[label])
        paths=[trial/"images"/label/(r["filename"]+".png") for r in rows]
        meta=dict(run=identity,source=label,physical_sha256=physical,ordered_receipts_sha256=receipts)
        if marker.is_file():
            old=read(marker)
            archive_sha=old["archive_sha256"]
        else:
            with grid.score_precision():
                grid.cache_features(archive,gpu,rows,paths,spec["scorer"],meta)
            archive_sha=digest(archive)
        mat=data.checked_feature(archive,rows,archive_sha,dict(spec["scorer"],**meta,image_hashes=image_hashes[label]))
        score=fid_terms(mat,real)["fid"]
        details=dict(run=identity,source="new physical FID40",physical=physical,n=len(rows),real_n=len(real),fid=score,
            archive=str(archive.relative_to(parent.ROOT)),archive_sha256=archive_sha,features_sha256=sha_tensor(torch.from_numpy(mat)),
            ordered_receipts_sha256=receipts)
        if marker.exists():
            poll.store_result(marker,dict(**details,wall_seconds_this_attempt=old["wall_seconds_this_attempt"],
                                           first_to_completion_seconds=old["first_to_completion_seconds"]))
        else:
            elapsed=(datetime.now(timezone.utc)-datetime.fromisoformat(first_started)).total_seconds()
            record(marker,dict(**details,wall_seconds_this_attempt=time.monotonic()-start,
                               first_to_completion_seconds=elapsed),immutable=True)
        actual=read(marker)
        times.append(actual["wall_seconds_this_attempt"])
        entry={k:actual[k] for k in ("source","physical","fid","archive","archive_sha256","features_sha256")}
        cached[physical]=entry
        queried.append(dict(**entry,reused=False,trial=digest(marker)))
        return entry["fid"]

    best,value,proposals,reason=walk(spec["center"],source["gains"],source["scores"][CENTER],source["scores"][original],measure)
    key=original if best==source["gains"] else CENTER if best==spec["center"] else gain_name(best)
    winner_weights=weights[aliases[key]]
    frozen=folder/"winner_packed.pt"
    if not frozen.exists():
        save_tensors(frozen,winner_weights)
    saved=load_tensors(frozen)
    if (set(saved)!=set(grid.KV) or any(not torch.equal(saved[n],winner_weights[n]) for n in grid.KV)
            or objhash({n:sha_tensor(v) for n,v in saved.items()})!=hashes[key]):
        raise ValueError("Exported winning static weights differ from native search")
    result=dict(protocol=plan,impl=impl,run=run,fit_n=len(rows),real_n=len(real),real_features=metrics["real_features"],
                prior=original,prior_gains=source["gains"],prior_fid=source["scores"][original],center_fid=source["scores"][CENTER],
                winner=key,gains=best,fid=value,physical=hashes[key],stop_reason=reason,proposals=proposals,observations=queried,
                native_base=str(parent.STATE.relative_to(parent.ROOT)),base_fingerprint=read(parent.CONFIG)["state_fingerprint"],
                packed_weights=str(frozen.relative_to(parent.ROOT)),packed_sha256=digest(frozen),new_images=sum(not t["reused"] for t in queried)*len(rows),
                reverse_sweeps=0,trial_measured_seconds=sum(times))
    dest=OUT/"fit.json"
    duration=read(dest)["wall_seconds_this_attempt"] if dest.exists() else time.monotonic()-t0
    poll.store_result(dest,dict(**result,wall_seconds_this_attempt=duration))
    print("Refined physical FID40 winner",best,value,"new training images",result["new_images"],flush=True)


def search_winner(scores):
    vals=[scores[k]["fid"] for k in ELIGIBLE]
    if not np.isfinite(vals).all():
        raise ValueError("Incomplete FID100 query")
    return ELIGIBLE[int(np.argmin(vals))]


def add_prior_banks(stage,spec,rows,embeddings):
    """Use the prior standalone evaluator to reauthenticate its public score and each source."""
    folder=poll.OUT/stage
    marker=folder/("selection.json" if stage=="search" else "completion.json")
    if not marker.exists():
        raise ValueError(f"Prior observed-endpoint {stage} must be measured first")
    prior_impl=digest(poll.OUT/"implementation.json")
    poll.evaluate(stage,spec,rows,prior_impl)
    result=read(marker)
    catalog,reference,ref_sha,controls,peers=poll.ev.peer_banks(stage,spec,rows,embeddings)
    if result["reference_sha256"]!=ref_sha or result["n"]!=len(rows):
        raise ValueError("Prior policy used a different reference or panel")
    for label,entry in result["sources"].items():
        feature=parent.ROOT/entry["features"]
        physical=result["physical"][label]
        if physical in catalog:
            matrix,_,_,archive=catalog[physical]
            if archive!=entry["feature_sha256"]:
                raise ValueError("Prior policy and FD disagree on a shared physical bank")
        else:
            matrix,_=read_feature(feature,rows,entry["feature_sha256"],spec["scorer"])
            catalog[physical]=(matrix,feature.parent.parent,feature.stem,entry["feature_sha256"])
        if entry["physical"]!=physical or abs(result["scores"][label]["fid"]-fid_terms(matrix,reference)["fid"])>1e-7:
            raise ValueError("Prior policy source FID no longer reproduces")
    return catalog,reference,ref_sha,controls,{**peers,"prior_poll":digest(marker)},result


def timing_from_prior(prior,physical):
    by_hash={h:k for k,h in prior["physical"].items()}
    if not set(physical.values())<=set(by_hash):
        return None
    src=prior["timing"]
    if digest(parent.ROOT/src["path"])!=src["sha256"]:
        raise ValueError("Prior timing receipt changed")
    return dict(scope="reused verified prior poll co-timing session",session=src["session"],path=src["path"],
                sha256=src["sha256"],arm={a:src["arm"][by_hash[h]] for a,h in physical.items()},
                seconds={a:src["seconds"][by_hash[h]] for a,h in physical.items()},new_warmup_calls=0,new_timed_calls=0)


def validated_fit(impl):
    info=read(OUT/"fit.json")
    ex=OUT/"fit/execution.json"
    if (info["impl"]!=impl or info["protocol"]!=digest(OUT/"protocol.json") or info["run"]!=digest(ex)
            or read(ex)["prior"]!=digest(poll.OUT/"fit.json") or digest(parent.ROOT/info["packed_weights"])!=info["packed_sha256"]
            or info["base_fingerprint"]!=read(parent.CONFIG)["state_fingerprint"]):
        raise ValueError("Refined FID40 checkpoint or run changed")
    weights=load_tensors(parent.ROOT/info["packed_weights"])
    if objhash({n:sha_tensor(v) for n,v in weights.items()})!=info["physical"] or set(weights)!=set(grid.KV):
        raise ValueError("Wrong FID40 packed gain checkpoint")
    prior=read(poll.OUT/"fit.json")
    execution=read(ex)
    if info["prior"]!=prior["winner"] or info["prior_gains"]!=prior["gains"] or info["prior_fid"]!=prior["scores"][prior["winner"]]:
        raise ValueError("Incorrect original FID40 starting point")
    rows=read(parent.OUT/"fit.json")
    cached={prior["physical"][k]:prior["scores"][k] for k in poll.OPTIONS}
    observations=info["observations"]
    def observed(point,index,kind):
        key=gain_name(point)
        signature=execution["physical"][key]
        item=observations[index]
        if (item["physical"]!=signature or item["reused"]!=(signature in cached)
                or digest(parent.ROOT/item["archive"])!=item["archive_sha256"]):
            raise ValueError("Changed observed physical point or archive")
        if signature in cached:
            if item["fid"]!=cached[signature]:
                raise ValueError("Inconsistent reused fit observation")
        else:
            trial=OUT/"fit"/f"trial_{index:02d}"
            trial_ex=read(trial/"execution.json")
            source_score=read(trial/"score.json")
            identity=digest(trial/"execution.json")
            if (digest(trial/"score.json")!=item["trial"] or source_score["run"]!=identity or
                    any(source_score[k]!=item[k] for k in ("fid","archive","archive_sha256","features_sha256","physical"))
                    or trial_ex["parent"]!=info["run"] or trial_ex["params"]!=point or trial_ex["kind"]!=kind
                    or trial_ex["previous"]!=objhash(observations[:index])):
                raise ValueError("Line-search decisions or original measurements changed")
            receipts,_=data.measured_images(trial,rows,identity,[key])
            if source_score["ordered_receipts_sha256"]!=receipts:
                raise ValueError("Line-search PNG receipts changed")
            cached[signature]=source_score["fid"]
        return item["fid"]
    best,score,steps,reason=walk(prior["points"][CENTER],prior["gains"],prior["scores"][CENTER],info["prior_fid"],observed)
    if (best!=info["gains"] or score!=info["fid"] or steps!=info["proposals"] or reason!=info["stop_reason"]
            or len(steps)!=len(observations) or info["physical"]!=execution["physical"][info["winner"]]
            or info["gains"]!=execution["available_points"][info["winner"]]):
        raise ValueError("Published FID40 line-search winner disagrees with its verified history")
    return info


def evaluate(stage,spec,rows,impl):
    fit_info=validated_fit(impl)
    folder=OUT/stage
    out=folder/("selection.json" if stage=="search" else "completion.json")
    emb=embedding_receipt(rows)
    catalog,reference,refhash,controls,peers,prior=add_prior_banks(stage,spec,rows,emb)
    selection=OUT/"search/selection.json"
    line_gain=fit_info["gains"]
    selection_sha=None
    if stage=="confirm":
        saved=read(selection)
        picked=search_winner(saved["scores"])
        if (saved["fit"]!=digest(OUT/"fit.json") or saved["winner"]!=picked or saved["impl"]!=impl or
                saved["gains"]!=saved["points"][picked] or saved["physical"][LINE]!=fit_info["physical"]):
            raise ValueError("Changed refined FID100 policy")
        line_gain=saved["gains"]
        selection_sha=digest(selection)
    points={parent.BASE:[0.,0.],CENTER:spec["center"],PRIOR:prior["points"][poll.POLL],
            LINE:line_gain,FD:controls[FD]}
    bank,aliases,all_physical=parent.packed_weights(points)
    physical={key:all_physical[key] for key in EVAL_ROLES}
    if ((stage=="search" and physical[LINE]!=fit_info["physical"]) or physical[PRIOR]!=prior["physical"][poll.POLL]
            or (stage=="confirm" and physical[LINE]!=saved["selected_physical"])):
        raise ValueError("Query or deployment physical gain does not match frozen policy")
    _,needed=fd.routing(EVAL_ROLES,physical,catalog)
    if any(key!=LINE for key in needed):
        raise ValueError("A declared comparison bank is missing")
    common=dict(impl=impl,fit=digest(OUT/"fit.json"),stage=stage,selection=selection_sha,
                manifest=spec["panels"][stage]["manifest"],points=points,physical=physical,peers=peers,
                reference_sha256=refhash,reference_policy=spec["scorer"],fixed_reduction=stage=="search")
    ex=folder/"execution.json"
    record(ex,dict(**common,embeddings=emb,generated=needed),immutable=True)
    run=digest(ex)
    timing=None
    if stage=="confirm" and not needed:
        timing=timing_from_prior(prior,physical)
        if timing is None:
            for p in (fd.OUT,parent.OUT):
                timing=poll.borrowed_clock(p,rows,physical)
                if timing is not None:
                    break
    deploy=None
    if (needed or stage=="confirm" and timing is None) and not out.exists():
        parent.runtime()
        deploy=grid.Deployment({parent.BASE:bank[parent.BASE],**{a:bank[aliases[a]] for a in EVAL_ROLES}},mixed=False)
    if needed:
        ctx=(parent.FixedPixArtDown(deploy.native.transformer).enabled() if deploy is not None and stage=="search" else nullcontext())
        with ctx:
            fresh,receipt=grid.measure(folder,rows,needed,run,spec["scorer"],deploy)
        for a in needed:
            catalog[physical[a]]=(fresh[a],folder,a,receipt["feature_sha256"][a])
    matrices={a:catalog[h][0] for a,h in physical.items()}
    scores={a:fid_terms(m,reference) for a,m in matrices.items()}
    sources={}
    for a,h in physical.items():
        _,root,tag,archive=catalog[h]
        sources[a]=dict(physical=h,feature_sha256=archive,features=str((root/"features"/(tag+".npz")).relative_to(parent.ROOT)))
    receipt=dict(**common,run=run,status="measured",n=len(rows),scores=scores,sources=sources,
                 new_images=len(needed)*len(rows),generated_labels=needed)
    if stage=="search":
        chosen=search_winner(scores)
        receipt.update(winner=chosen,gains=points[chosen],selected_physical=physical[chosen],
                       eligible=list(ELIGIBLE),delta_to_prior=scores[chosen]["fid"]-scores[PRIOR]["fid"])
    else:
        if timing is None:
            representative={}
            timed={a:representative.setdefault(h,a) for a,h in physical.items()}
            arms=list(representative.values())
            timing_file=folder/"latency.json"
            if out.exists() and not timing_file.exists():
                raise ValueError("Missing published line-search co-timing")
            times=grid.benchmark(folder,deploy,rows,arms,run)
            timing=dict(scope="new ordinary co-timing session",session=run,path=str(timing_file.relative_to(parent.ROOT)),
                        sha256=digest(timing_file),arm=timed,seconds={a:times[k] for a,k in timed.items()},
                        new_warmup_calls=3*len(arms),new_timed_calls=10*len(arms))
        receipt.update(gains=points[LINE],selected_physical=physical[LINE],timing=timing,
                       contrasts={a:paired_estimates(matrices[LINE],matrices[a],reference,groups(rows)) for a in (CENTER,PRIOR,FD)})
    poll.store_result(out,receipt)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",nargs="?",choices=("register","fit","search","confirm"))
    ap.add_argument("--register",action="store_true")
    args=ap.parse_args()
    if args.register and args.stage not in (None,"register") or not args.register and args.stage is None:
        ap.error("Choose --register or a single stage")
    stage="register" if args.register else args.stage
    spec,panels=load()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/".lock").open("a+b") as fh:
        fcntl.flock(fh,fcntl.LOCK_EX|fcntl.LOCK_NB)
        impl=bind(register(spec))
        if stage=="register":
            return
        if stage=="fit":
            fit(spec,panels["fit"],impl)
        elif stage=="confirm":
            if not (OUT/"search/selection.json").exists():
                raise ValueError("Complete FID100 selection before ordinary FID400")
            evaluate("search",spec,panels["search"],impl)
            evaluate("confirm",spec,panels["confirm"],impl)
        else:
            evaluate(stage,spec,panels[stage],impl)


if __name__=="__main__":
    main()
