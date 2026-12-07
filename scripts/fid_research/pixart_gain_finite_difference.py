"""Direct FID secant control for the two native PixArt text gains."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import fcntl
from pathlib import Path
import time

import numpy as np
import torch

import pixart_trajectory_gain as parent
import pixart_kv_fid_search as grid
from blackwell_quant.evaluation import ImageEvaluator
from pixart_last_step_fit import read, sha_tensor
from pixart_last_step_paired2000 import groups, objhash, paired_estimates
from pixart_terminal_gradient import digest, record
from pixart_trajectory_metric import generated_features, objective, training_reference
from pixart_trajectory_panel import RADII, load
from search_fid_features import fid_terms

OUT=parent.OUT.parent/"trajectory_gain_finite_difference_v1"
BASE,CENTER=parent.BASE,parent.CENTER
PROBES=("k_minus","k_plus","v_minus","v_plus")
OPTIONS=(CENTER,"secant_0","secant_1")
H=.125


def probes(center):
    c=np.asarray(center,dtype=np.float64)
    if c.shape!=(2,) or not np.isfinite(c).all():
        raise ValueError("Invalid gain center")
    return {key:(c+s*H*np.eye(2)[axis]).tolist() for key,(axis,s) in
            zip(PROBES,((0,-1),(0,1),(1,-1),(1,1)),strict=True)}


def design():
    spec,panels=load()
    if spec["center"]!=[.5,.5] or RADII!=[.25,.5]:
        raise ValueError("Parent center or search radii changed")
    impl=read(parent.OUT/"implementation.json")
    if (impl["protocol"]!=digest(parent.OUT/"protocol.json") or
            any(digest(parent.ROOT/k)!=v for k,v in impl["sources"].items())):
        raise ValueError("Changed parent implementation")
    plan=dict(parent_protocol=digest(parent.OUT/"protocol.json"),parent_impl=digest(parent.OUT/"implementation.json"),
        center=spec["center"],panels=spec["panels"],reference=spec.get("real_training"),real_fit2500_sha256=digest(
            parent.ROOT/"results/fid_protocol/real_fit2500/real_fit2500.json"),
        calibration=spec["calibration"],center_physical_search=spec["grid_selection"],scorer=spec["scorer"],
        probe_step=H,physical_probes=probes(spec["center"]),radii=RADII,
        fit="Same 40 rows, seeds, 1024/20-step CFG 4.5, fixed-order native down and 2500 training real features as full trajectory training. "
            "Four physical endpoints at center +/- .125 per axis. Central derivatives of actual empirical FID and the scalar product "
            "of the center FID feature cotangent with symmetric feature differences. Only the former defines descent. "
            "Report both components and norms, component signs and cosines against full and terminal STE. Zero-vector cosine is undefined.",
        search="Freeze center minus radius times true-FID secant normalized by max absolute component, FP32 gains, radii .25/.5. "
               "First minimum among center and two candidates on identical 100 fixed-order prompts/matched references. Reuse exactly "
               "matching parent physical banks verified against per-PNG and feature hashes, scoring policy and IDs. Measure remaining arms.",
        confirm="Unconditional comparison on parent 400 ordinary deployment prompts: frozen secant winner vs grid center and full-STE "
                "search winner. Same physical arms share one bank. Fresh 3-warmup/10-timed interleaved benchmarks of distinct compared "
                "arms; report actual FID, paired contrasts and latency. Holdout results never influence fit or search.",
        timing="Record per-attempt active stage durations (including restart work); fit separates new probe synthesis+scoring from "
               "shared center origin and optional parent-gradient comparison. Native deployment co-timing is separate.")
    path=OUT/"protocol.json"
    if path.exists():
        if read(path)["design"]!=plan:
            raise ValueError("Frozen finite-difference plan changed")
    else:
        if any((parent.OUT/stage/"execution.json").exists() for stage in ("pilot","fit","search","confirm")):
            raise ValueError("Register before parent trajectory execution starts")
        record(path,dict(registered_utc=datetime.now(timezone.utc).isoformat(),design=plan),immutable=True)
    return spec,panels


def bind():
    src=Path(__file__).resolve()
    path=OUT/"implementation.json"
    if not path.exists() and any((OUT/k/"execution.json").exists() for k in ("fit","search","confirm")):
        raise ValueError("Bind implementation before first physical probe")
    files=[src,Path(grid.__file__),Path(parent.__file__),src.with_name("pixart_trajectory_metric.py"),
           src.with_name("pixart_trajectory_panel.py"),src.with_name("pixart_secant_trajectory.py"),
           parent.ROOT/"scripts/search_fid_features.py"]
    record(path,dict(protocol=digest(OUT/"protocol.json"),
                     sources={str(p.resolve().relative_to(parent.ROOT)):digest(p) for p in files}),immutable=True)
    return digest(path)


def secants(scores,features,cot):
    grad,projected=[],[]
    for minus,plus in (PROBES[:2],PROBES[2:]):
        diff=(features[plus].astype(np.float64)-features[minus].astype(np.float64))/(2*H)
        if diff.shape!=cot.shape or not np.isfinite(diff).all():
            raise ValueError("Endpoint features and center cotangent disagree")
        grad.append((scores[plus]-scores[minus])/(2*H))
        projected.append(float(np.vdot(cot,diff)))
    if not np.isfinite([*grad,*projected]).all():
        raise ValueError("Nonfinite secant")
    return grad,projected


def vector_stats(vec):
    g=np.asarray(vec,dtype=np.float64)
    return dict(components=g.tolist(),sign=np.sign(g).astype(int).tolist(),l2=float(np.linalg.norm(g)),
                linf=float(np.max(np.abs(g))))


def cosine(a,b):
    a,b=np.asarray(a),np.asarray(b)
    divisor=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.clip(np.vdot(a,b)/divisor,-1,1)) if divisor else None


def candidate_points(center,gradient):
    unit=parent.direction(gradient)
    return {BASE:[0.,0.],CENTER:list(center),**{label:(np.array(center)+radius*unit).astype(np.float32).astype(float).tolist()
           for label,radius in zip(OPTIONS[1:],RADII,strict=True)}}


def measured_source(path, expected):
    got=read(path)
    if any(got.get(k)!=v for k,v in expected.items()):
        raise ValueError(f"Changed source at {path}")


def center_images(rows,impl,emb):
    folder=parent.OUT/"fit"
    receipts=[folder/"rows"/(r["filename"]+".json") for r in rows]
    if not all(p.exists() for p in receipts):
        return None
    ex=folder/"execution.json"
    measured_source(ex,dict(impl=impl,embeddings=emb,rows=[r["id"] for r in rows],gains=[.5,.5],mode="fit"))
    run=digest(ex)
    images=[]
    for r,p in zip(rows,receipts,strict=True):
        image=folder/"images"/(r["filename"]+".png")
        measured_source(p,dict(run=run,id=r["id"],seed=r["seed"],png=digest(image)))
        images.append(image)
    return images


def fit(spec,rows,impl):
    from pixart_secant_trajectory import OUT as observed, capture_secant_trajectories
    parent.runtime()
    start=time.monotonic()
    folder=OUT/"fit"
    emb=parent.embeddings(rows)
    points={BASE:[0.,0.],CENTER:spec["center"],**probes(spec["center"])}
    bank,aliases,hashes=parent.packed_weights(points)
    peer_hash=digest(parent.OUT/"implementation.json")
    ex=folder/"execution.json"
    if ex.exists():
        use_parent=read(ex)["reuse_parent_center"]
        images=center_images(rows,peer_hash,emb) if use_parent else None
        if use_parent and images is None:
            raise ValueError("A previously verified center is missing")
    else:
        images=center_images(rows,peer_hash,emb)
        use_parent=images is not None
    arms=list(dict.fromkeys(aliases[k] for k in PROBES))
    if not use_parent and aliases[CENTER] not in arms:
        arms.append(aliases[CENTER])
    record(ex,dict(impl=impl,stage="fit",fixed_down=True,embeddings=emb,manifest=spec["panels"]["fit"]["manifest"],
        parent_impl=peer_hash,scorer=spec["scorer"],physical=hashes,aliases=aliases,arms=arms,reuse_parent_center=use_parent,
        reused_center_image_sha256=None if images is None else objhash([digest(p) for p in images])),immutable=True)
    run=digest(ex)
    if (folder/"completion.json").exists():
        measured_source(folder/"completion.json",dict(run=run,physical=hashes))
        return
    deploy=grid.Deployment({a:bank[a] for a in dict.fromkeys([BASE,*arms])},mixed=False)
    control=parent.FixedPixArtDown(deploy.native.transformer)
    order=grid.orders(rows,arms,"supplement/physical-secants/fit")
    gpu=ImageEvaluator(device="cuda",batch_size=8)
    measured=time.monotonic()
    with control.enabled(), capture_secant_trajectories(deploy,folder,run,hashes,arms):
        per_png=[grid.row_images(folder,r,order[r["id"]],run,deploy) for r in rows]
    synthesis_time=time.monotonic()-measured
    score_start=time.monotonic()
    def paths(arm):
        return [folder/"images"/arm/(r["filename"]+".png") for r in rows]
    with grid.score_precision():
        matrices={a:grid.cache_features(folder/"features"/(a+".npz"),gpu,rows,paths(a),spec["scorer"],
                     dict(run=run,source=a,physical_sha256=hashes[a],ordered_receipts_sha256=objhash(per_png)))
                  for a in arms if a!=aliases[CENTER]}
    endpoint_archives={k:digest(folder/"features"/(aliases[k]+".npz")) for k in PROBES}
    center=parent.shared_center_features(gpu,rows,images if use_parent else paths(aliases[CENTER]),spec)
    matrices[aliases[CENTER]]=center
    real=training_reference(rows)
    center_fid,cot=objective(center,real)
    endpoints={k:matrices[aliases[k]] for k in PROBES}
    scores={k:fid_terms(v,real)["fid"] for k,v in endpoints.items()}
    physical,projected=secants(scores,endpoints,cot)
    record(folder/"completion.json",dict(run=run,physical=hashes,fit_manifest=spec["panels"]["fit"]["manifest"],
        ordered_receipts_sha256=objhash(per_png),center_features=sha_tensor(torch.from_numpy(center)),
        endpoint_features={k:sha_tensor(torch.from_numpy(v)) for k,v in endpoints.items()},endpoint_archives=endpoint_archives,
        real_features=sha_tensor(torch.from_numpy(real)),center_fid=center_fid,endpoint_fids=scores,
        cotangent_sha256=sha_tensor(torch.from_numpy(cot)),fid_secant=vector_stats(physical),
        projected_feature_secant=vector_stats(projected),two_secants_cosine=cosine(physical,projected),
        points=candidate_points(spec["center"],physical),native_validation=control.validation,
        trajectory_capture_sha256=digest(observed/"capture.json"),
        synthesis_seconds_this_attempt=synthesis_time,feature_and_solver_seconds_this_attempt=time.monotonic()-score_start,
        fit_wall_seconds_this_attempt=time.monotonic()-start,reused_parent_center=use_parent,
        physical_probe_images=len(set(aliases[k] for k in PROBES))*len(rows),
        method_note="Center may be shared. Probe wall time includes passive sampled-latent capture and its validation. "
                    "Other-method VJP work, held-out search, and ordinary confirmation excluded."),immutable=True)


def compare(spec):
    peer_path=parent.OUT/"fit/completion.json"
    own_path=OUT/"fit/completion.json"
    peer,own=read(peer_path),read(own_path)
    measured_source(parent.OUT/"fit/execution.json",dict(impl=digest(parent.OUT/"implementation.json"),gains=spec["center"],mode="fit"))
    if (own["run"]!=digest(OUT/"fit/execution.json") or peer["run"]!=digest(parent.OUT/"fit/execution.json")
            or peer["n"]!=40 or peer["features"]!=own["center_features"] or abs(peer["fid"]-own["center_fid"])>1e-7):
        raise ValueError("STE and finite differences did not use identical realized center image features and FID")
    vectors={"fid_secant":own["fid_secant"]["components"],"feature_secant":own["projected_feature_secant"]["components"],
             **{k:peer[k+"_gradient"] for k in parent.FAMILIES}}
    report=dict(parent_fit=digest(peer_path),secant_fit=digest(own_path),vectors={k:vector_stats(v) for k,v in vectors.items()},
        comparisons={f"{k}_vs_{m}":dict(cosine=cosine(vectors[k],vectors[m]),
                     sign_agreement=(np.sign(vectors[k])==np.sign(vectors[m])).tolist())
                     for k in ("fid_secant","feature_secant") for m in parent.FAMILIES},
        secant_fit_wall_seconds_this_attempt=own["fit_wall_seconds_this_attempt"],parent_fit_reported_seconds=peer["session_wall_seconds"],
        timing_note="Parent records from center capture through per-step VJPs, after model construction. The secant receipt "
                    "separately times four probe sweeps, scoring, and whole-stage wall time. Shared center capture excluded when reused.")
    record(OUT/"fit/ste_comparison.json",report,immutable=True)


def verified_peer(stage,spec,rows,emb):
    folder=parent.OUT/stage
    path=folder/("selection.json" if stage=="search" else "completion.json")
    result=read(path)
    fit_path=parent.OUT/"fit/completion.json"
    points=read(fit_path)["points"]
    _,aliases,physical=parent.packed_weights(points)
    if stage=="search":
        roles=aliases
        measured_source(path,dict(physical=physical,aliases=aliases,points=points,fit=digest(fit_path)))
        parent_selection=None
    else:
        search=parent.OUT/"search/selection.json"
        selected=read(search)
        if (selected["fit"]!=digest(fit_path) or selected["points"]!=points or selected["aliases"]!=aliases
                or selected["physical"]!=physical or selected["winners"]!=parent.choose(points,aliases,selected["scores"])):
            raise ValueError("Parent winner differs from its frozen FID search")
        roles={BASE:BASE,CENTER:aliases[CENTER],**{k:aliases[v] for k,v in selected["winners"].items()},grid.MIXED:grid.MIXED}
        measured_source(path,dict(status="measured",selection=digest(search),roles=roles,points=points))
        parent_selection=digest(search)
    ex=folder/"execution.json"
    measured_source(ex,dict(impl=digest(parent.OUT/"implementation.json"),fit=digest(fit_path),manifest=spec["panels"][stage]["manifest"],
                    embeddings=emb,roles=roles,physical=physical,deterministic_reduction=stage=="search",selection=parent_selection))
    banks,report=grid.measure(folder,rows,list(dict.fromkeys(roles.values())),digest(ex),spec["scorer"],deployment=None)
    for k,v in report.items():
        if k=="scores":
            for arm,terms in v.items():
                if terms.keys()!=result["scores"][arm].keys() or any(abs(x-result["scores"][arm][t])>1e-7 for t,x in terms.items()):
                    raise ValueError("Parent feature FID differs from published scores")
        elif result[k]!=v:
            raise ValueError("Parent FID source differs for "+k)
    physical_to_arm={physical[a]:a for a in banks if a not in ("reference",grid.MIXED)}
    return banks,report,physical_to_arm,path


def winner(scores):
    return min(OPTIONS,key=lambda arm:scores[arm]["fid"])


def routing(labels,hashes,peer):
    """Share bank indices only on whole-checkpoint identity in the same measurement protocol."""
    known=dict(peer)
    needed=[]
    mapping={}
    for label in labels:
        signature=hashes[label]
        if signature in peer:
            mapping[label]=("parent",peer[signature])
        else:
            if signature not in known:
                known[signature]=label
                needed.append(label)
            mapping[label]=("new",known[signature])
    return mapping,needed


def evaluate(stage,spec,rows,impl):
    parent.runtime()
    start=time.monotonic()
    folder=OUT/stage
    own_fit=OUT/"fit/completion.json"
    actual=read(own_fit)
    fitted=actual["points"]
    gradient=actual["fid_secant"]["components"]
    if fitted!=candidate_points(spec["center"],gradient) or actual["run"]!=digest(OUT/"fit/execution.json"):
        raise ValueError("Physical secant direction differs from fit")
    emb=parent.embeddings(rows)
    peer,report,available,peer_path=verified_peer(stage,spec,rows,emb)
    points=dict(fitted)
    choose_path=OUT/"search/selection.json"
    if stage=="search":
        labels=list(OPTIONS)
        choose_sha=None
    else:
        selected=read(choose_path)
        if (selected["fit"]!=digest(own_fit) or selected["points"]!=fitted or selected["winner"]!=winner(selected["scores"])
                or selected["parent_result"]!=digest(parent.OUT/"search/selection.json")):
            raise ValueError("Changed finite-difference search winner")
        full=read(parent.OUT/"search/selection.json")
        points.update(secant=fitted[selected["winner"]],full=full["points"][full["winners"]["full"]])
        labels=["secant",CENTER,"full"]
        choose_sha=digest(choose_path)
    bank,aliases,hashes=parent.packed_weights(points)
    mapping,needed=routing(labels,hashes,available)
    # Bank construction deduplicates against BASE too. Alias used for installation may differ from new row label.
    deploy_weights={BASE:bank[BASE],**{label:bank[aliases[label]] for label in labels}}
    ex=folder/"execution.json"
    record(ex,dict(impl=impl,fit=digest(own_fit),selection=choose_sha,manifest=spec["panels"][stage]["manifest"],embeddings=emb,
        physical=hashes,order_policy="category-balanced cyclic Latin blocks over new arms only",parent_result=digest(peer_path),
        parent_execution=digest(peer_path.parent/"execution.json"),mapping={k:list(v) for k,v in mapping.items()},generated=needed,
        fixed_down=stage=="search"),immutable=True)
    run=digest(ex)
    done=folder/("selection.json" if stage=="search" else "completion.json")
    if done.exists():
        measured_source(done,dict(run=run,physical=hashes,fit=digest(own_fit),parent_result=digest(peer_path)))
        return
    deploy=grid.Deployment(deploy_weights,mixed=False) if needed or stage=="confirm" else None
    new_banks,new_report={},None
    reference_repeat=None
    if needed:
        context=parent.FixedPixArtDown(deploy.native.transformer).enabled() if stage=="search" else nullcontext()
        with context:
            new_banks,new_report=grid.measure(folder,rows,needed,run,spec["scorer"],deploy)
        # The peer verifies its feature provenance against the current JPEG bytes. All
        # new and borrowed arms are scored against this one canonical reference below.
        fresh=new_banks["reference"].astype(np.float64)
        canonical=peer["reference"].astype(np.float64)
        drift=fresh-canonical
        reference_repeat=dict(new_reference_sha256=new_report["feature_sha256"]["reference"],
            canonical_reference_sha256=report["feature_sha256"]["reference"], max_abs=float(np.abs(drift).max()),
            max_row_relative_l2=float(np.max(np.linalg.norm(drift,axis=1)/np.maximum(np.linalg.norm(canonical,axis=1),1e-12))))
    banks={label:(peer if source=="parent" else new_banks)[a] for label,(source,a) in mapping.items()}
    scores={a:fid_terms(x,peer["reference"]) for a,x in banks.items()}
    sources={label:dict(dataset=source,arm=a,physical=hashes[label],
        feature_sha256=(report if source=="parent" else new_report)["feature_sha256"][a],
        relative_features=str((peer_path.parent if source=="parent" else folder).relative_to(parent.ROOT)/"features"/(a+".npz")))
        for label,(source,a) in mapping.items()}
    receipt=dict(run=run,fit=digest(own_fit),n=len(rows),parent_result=digest(peer_path),points=points,physical=hashes,
        scores=scores,sources=sources,new_images=len(needed)*len(rows),reference_repeat=reference_repeat,reference_sha256=report["feature_sha256"]["reference"],
        measurement_wall_seconds_this_attempt=time.monotonic()-start)
    if stage=="search":
        selected=winner(scores)
        full=read(peer_path)
        winners={k:dict(name=arm,params=full["points"][arm],fid=report["scores"][full["aliases"][arm]]["fid"])
                 for k,arm in full["winners"].items()}
        receipt.update(winner=selected,gains=points[selected],parent_winners=winners,
                       secant_minus_full=scores[selected]["fid"]-winners["full"]["fid"])
    else:
        physical_to_label={}
        for label in labels:
            physical_to_label.setdefault(hashes[label],label)
        seconds=grid.benchmark(folder,deploy,rows,list(physical_to_label.values()),run)
        contrast={k:paired_estimates(banks["secant"],banks[k],peer["reference"],groups(rows)) for k in (CENTER,"full")}
        receipt.update(status="measured",selection=choose_sha,contrasts=contrast,
                       seconds={k:seconds[physical_to_label[hashes[k]]] for k in labels},latency=digest(folder/"latency.json"),
                       total_with_cotiming_seconds_this_attempt=time.monotonic()-start)
    record(done,receipt,immutable=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("registration","fit","compare","search","confirm"))
    args=p.parse_args()
    spec,panels=design()
    with (OUT/".lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        impl=bind()
        stage=args.stage
        if stage=="registration":
            return
        markers={"fit":"fit/completion.json","compare":"fit/ste_comparison.json","search":"search/selection.json","confirm":"confirm/completion.json"}
        start=time.monotonic()
        attempts=OUT/"attempts"
        attempts.mkdir(exist_ok=True)
        num=len(list(attempts.glob(stage+"-*.json")))
        clock=attempts/f"{stage}-{num:04d}.json"
        when=datetime.now(timezone.utc).isoformat()
        record(clock,dict(started=when,open=True),immutable=True)
        try:
            if stage=="fit":
                fit(spec,panels["fit"],impl)
            elif stage=="compare":
                compare(spec)
            else:
                compare(spec)
                evaluate(stage,spec,panels[stage],impl)
        finally:
            # An open attempt identifies a killed process whose duration is unknown.
            record(clock,dict(started=when,open=False,elapsed_seconds=time.monotonic()-start,
                result_exists=(OUT/markers[stage]).is_file(),finished=datetime.now(timezone.utc).isoformat()))


if __name__=="__main__":
    main()
