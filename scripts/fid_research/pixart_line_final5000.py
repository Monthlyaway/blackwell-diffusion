"""Conditional single-candidate FID5000 for the FID40 adaptive K/V line search."""
import argparse
from datetime import datetime,timezone
import fcntl
from pathlib import Path

import numpy as np
from scipy.stats import t

import pixart_physical_final5000 as peer
import pixart_physical_line_search as line
from compare_flux_supervisors import read_feature
from pixart_terminal_gradient import digest, record
from pixart_last_step_fit import read

OUT=line.OUT.parent/"trajectory_physical_line_final5000_v1"
BASE,CENTER,MIXED=peer.BASE,peer.CENTER,peer.MIXED
LINE="physical_line"
OTHER="physical_final_winner"
ROOT=line.parent.ROOT


def register():
    plan,spec,panels,rows=peer.register()
    files=[line.OUT/"protocol.json",line.OUT/"implementation.json",peer.OUT/"protocol.json",
           peer.previous.OUT/"protocol.json",peer.full.OUT/"protocol.json"]
    design=dict(model="PixArt-Σ",n=5000,final_manifest_sha256=plan["final_manifest_sha256"],ids=plan["final_ids_sha256"],
        groups=plan["labels_sha256"],references=plan["references"],settings=plan["settings"],scorer=plan["scorer"],
        parents=peer.lock_files(files),
        design_timing="After original five-point FID40 poll, before first new adaptive line query, held-out line FID100/400 or any common terminal generation.",
        gate="Freeze the line FID100-selected packed checkpoint. Require it to differ from original SVD32, half center and old "
             "poll (including its FID40 and FID100 selections). On ordinary FID400 it must beat original SVD32, half center "
             "and deployed prior poll strictly, with same-clock median latency <=1.05 times half center. Record aliases as "
             "inherited deployment identity with zero final generation, a failed gate with zero final generation. "
             "Freeze selection before common final data.",
        final="For a promoted distinct policy compare on the common registered final5000 panel against verified grid SVD32, "
              "half center and protected K/V. Also compare vs the registered physical-final winner when that gate passed. "
              "Reuse authentic compatible full-trajectory or physical-final candidate images/timing for identical packed weights, "
              "otherwise generate the one new candidate and freshly co-time all distinct reported arms. Use the exact same canonical "
              "real feature matrix, new-generation seeds and ordinary deployment recipe. Report controlled paired FID differences "
              "and ten-group jackknife t(9) intervals. Only measured points have FID/latency.")
    path=OUT/"protocol.json"
    if path.exists():
        if read(path)["plan"]!=design:
            raise ValueError("Changed line final5000 registration")
    else:
        if ((line.OUT/"fit/execution.json").exists() or peer.final_started() or (OUT/"execution.json").exists()
                or any((line.OUT/k/"execution.json").exists() for k in ("search","confirm"))):
            raise ValueError("Register final5000 before any new FID40 line query or common final image")
        record(path,dict(plan=design,registered_utc=datetime.now(timezone.utc).isoformat(),
                         line_fit_started=False,common_final_started=False),immutable=True)
    return design,spec,panels,rows


def bound():
    p=OUT/"implementation.json"
    record(p,dict(protocol=digest(OUT/"protocol.json"),sources=peer.lock_files([Path(__file__).resolve(),
        Path(peer.__file__),Path(line.__file__),Path(peer.full.__file__),Path(peer.grid.__file__),
        Path(peer.previous.__file__),Path(__file__).with_name("plot_pixart_physical_final.py")])),immutable=True)
    return digest(p)


def gate(candidate,by_role,fid,seconds):
    controls=(BASE,CENTER,line.PRIOR)
    if (not np.isfinite([fid[k] for k in (LINE,*controls)]).all() or
            not np.isfinite([seconds[LINE],seconds[CENTER]]).all() or min(seconds[LINE],seconds[CENTER])<=0):
        raise ValueError("Expected valid same-panel FID and same-stream latency")
    aliases=[k for k,h in by_role.items() if h==candidate]
    if aliases:
        return "inherited",aliases
    qualified=fid[LINE]<min(fid[k] for k in controls) and seconds[LINE]<=1.05*seconds[CENTER]
    return ("advanced" if qualified else "not_advanced"),[]


def select(spec,panels,impl,create=False):
    path=OUT/"selection.json"
    if path.exists():
        decision=read(path)
        peer.check_sources(decision["sources"])
        status,ids=gate(decision["packed"]["physical"],decision["compared_physical"],decision["fid400"],decision["seconds400"])
        if (decision["implementation"]!=impl or decision["protocol"]!=digest(OUT/"protocol.json") or
                status!=decision["status"] or ids!=decision["aliases"] or decision["advance"]!=(status=="advanced")):
            raise ValueError("Frozen line-final decision changed")
    else:
        if not create:
            raise peer.Pending("Awaiting frozen line-final selection")
        if peer.final_started():
            raise ValueError("Freeze before common final generation")
        paths=[line.OUT/k for k in ("fit.json","search/execution.json","search/selection.json","confirm/execution.json","confirm/completion.json")]
        peer.require_files(paths)
        limpl=digest(line.OUT/"implementation.json")
        for stage in ("search","confirm"):
            line.evaluate(stage,spec,panels[stage],limpl)
        report=read(paths[-1])
        rows=panels["confirm"]
        _,base,_,base_path=line.fd.verified_peer("confirm",spec,rows,line.embedding_receipt(rows))
        if (base["feature_sha256"]["reference"]!=report["reference_sha256"] or base["scores"][BASE]["fid"] is None
                or abs(report["scores"][CENTER]["fid"]-base["scores"][read(base_path)["roles"][CENTER]]["fid"])>1e-7):
            raise ValueError("FID400 reference or half-center differs")
        points={BASE:[0.,0.],CENTER:spec["center"],"physical":report["points"][LINE]}
        _,_,hashes=line.parent.packed_weights(points)
        timing=report["timing"]
        if (timing["sha256"]!=digest(ROOT/timing["path"]) or not timing["session"]
                or report["selected_physical"]!=hashes["physical"] or report["physical"][CENTER]!=hashes[CENTER]):
            raise ValueError("Line candidate identity or matched FID400 timing changed")
        compared={BASE:hashes[BASE],CENTER:hashes[CENTER],line.PRIOR:report["physical"][line.PRIOR],
                  "prior_fid40_endpoint":read(line.poll.OUT/"fit.json")["winner_physical"]}
        fid={k:report["scores"][k]["fid"] for k in (LINE,CENTER,line.PRIOR)}
        fid[BASE]=base["scores"][BASE]["fid"]
        status,aliases=gate(hashes["physical"],compared,fid,timing["seconds"])
        paths += [base_path,ROOT/timing["path"],line.poll.OUT/"fit.json",line.poll.OUT/"confirm/completion.json"]
        decision=dict(protocol=digest(OUT/"protocol.json"),implementation=impl,status=status,advance=status=="advanced",aliases=aliases,
                      gains=points["physical"],packed=hashes,compared_physical=compared,fid400=fid,seconds400=timing["seconds"],
                      matched_timing=dict(path=timing["path"],sha256=timing["sha256"],session=timing["session"]),
                      search_winner=read(line.OUT/"search/selection.json")["winner"],reference400=report["reference_sha256"],
                      sources=peer.lock_files(paths),frozen_utc=datetime.now(timezone.utc).isoformat())
        if peer.final_started():
            raise ValueError("Common final generation started during selection")
        record(path,decision,immutable=True)
    if not decision["advance"]:
        record(OUT/"completion.json",dict(status=decision["status"],n=0,new_images=0,aliases=decision["aliases"],
               protocol_sha256=digest(OUT/"protocol.json"),selection_sha256=digest(path)),immutable=True)
    return decision


def own_features(rows,run,policy,deploy):
    role="physical"
    folder=OUT/"ordinary"
    jpgs=[]
    receipts=[]
    for i,r in enumerate(rows):
        receipt=folder/"rows"/(r["filename"]+".json")
        receipts.append(peer.grid.row_images(folder,r,[role],run,None if receipt.exists() else deploy))
        jpgs.append(folder/"images"/role/(r["filename"]+".png"))
        if deploy is not None and (i+1)%100==0:
            print("Physical-line FID5000",i+1,"/",len(rows),flush=True)
    meta=dict(run=run,source=role,ordered_receipts_sha256=line.objhash(receipts))
    archive=folder/"features"/(role+".npz")
    lock=folder/"feature_receipt.json"
    if not archive.is_file():
        if deploy is None or lock.exists():
            raise ValueError("Missing published line-final features")
        with peer.grid.score_precision():
            peer.grid.cache_features(archive,peer.grid.ImageEvaluator(device="cuda",batch_size=8),rows,jpgs,policy,meta)
    source=dict(path=str(archive.relative_to(ROOT)),archive=digest(archive),generation=run)
    record(lock,dict(source=source,meta=meta),immutable=True)
    matrix,_=read_feature(archive,rows,source["archive"],dict(policy,**meta,image_hashes=[digest(p) for p in jpgs]))
    return matrix,source


def contrast(candidate,control):
    diff=np.array([a["fid"]-b["fid"] for a,b in zip(candidate,control,strict=True)])
    if diff.shape!=(11,) or not np.isfinite(diff).all():
        raise ValueError("Expected FID and ten balanced delete group FIDs")
    d=diff[1:]
    se=float(np.sqrt(.9*np.square(d-d.mean()).sum()))
    half=float(t.ppf(.975,9)*se)
    return dict(candidate="physical",control=OTHER,delta=float(diff[0]),delete_group_deltas=d.tolist(),se=se,
                approximate_t95=[float(diff[0]-half),float(diff[0]+half)],primary=False)


def compare_peer(plan,spec,panels,rows,decision):
    """Authenticate grid controls, full-STE reuse and the optional physical winner before using their results."""
    peer.require_files([peer.OUT/"completion.json",peer.full.OUT/"completion.json",peer.previous.OUT/"completion.json"])
    full_gate=read(peer.full.OUT/"selection.json")
    if full_gate!=peer.full.freeze(read(peer.full.OUT/"protocol.json")["spec"],spec,panels)[0]:
        raise ValueError("Changed full-STE final selection")
    parent_decision=dict(full_ste_gate=full_gate,roles={a:a for a in peer.ROLES},weights_sha256=decision["packed"])
    banks,scores,sources,clock,evidence=peer.final_public(plan,rows,parent_decision)
    peer_plan=read(peer.OUT/"protocol.json")["plan"]
    prior=peer.selection(peer_plan,spec,panels,digest(peer.OUT/"implementation.json"),create=False)
    evidence["physical_final"]=peer.lock_files([peer.OUT/"selection.json",peer.OUT/"completion.json"])
    if not prior["advance"]:
        return banks,scores,sources,clock,evidence,None
    # A completed peer revalidates the original ordinary images and features and the saved timing/session.
    peer.evaluate(peer_plan,rows,prior)
    rep=read(peer.OUT/"confirmation.json")
    peer_hash=prior["weights_sha256"]["physical"]
    p=rep["sources"]["physical"]
    if (rep["feature_sha256"]["reference"]!=sources["reference"]["archive"] or rep["labels"]!=plan["groups"]
            or rep["packed_sha256"]["physical"]!=peer_hash):
        raise ValueError("Physical finalist uses different weights, real features or jackknife groups")
    other_mat,_=read_feature(ROOT/p["path"],rows,p["archive"],plan["scorer"])
    other_scores=[v["physical"] for v in (rep["scores"],*rep["deleted_scores"])]
    other=dict(physical=peer_hash,gains=prior["gains"],source=p,scores=other_scores)
    evidence["physical_final"].update(peer.lock_files([peer.OUT/"confirmation.json",peer.OUT/"execution.json",ROOT/rep["timing"]["path"]]))
    if peer_hash==decision["packed"]["physical"]:
        banks["physical"],scores["physical"],sources["physical"]=other_mat,other_scores,p
        clock=dict(rep["timing"],reused=True)
    return banks,scores,sources,clock,evidence,other


def evaluate(plan,spec,panels,rows,d):
    if not d["advance"]:
        return
    banks,scores,sources,clock,evidence,other=compare_peer(plan,spec,panels,rows,d)
    pts={BASE:[0.,0.],CENTER:spec["center"],"physical":d["gains"]}
    distinct_other=other is not None and other["physical"]!=d["packed"]["physical"]
    if distinct_other:
        pts[OTHER]=other["gains"]
        clock=None  # No reused four-arm timing stream includes both distinct finalists.
    weights,aliases,packed=line.parent.packed_weights(pts)
    if (any(packed[k]!=h for k,h in d["packed"].items()) or (distinct_other and packed[OTHER]!=other["physical"])):
        raise ValueError("Different native packed state at final evaluation")
    fresh="physical" not in banks
    ex=OUT/"execution.json"
    record(ex,dict(protocol=digest(OUT/"protocol.json"),selection_sha256=digest(OUT/"selection.json"),
        manifest=plan["final_manifest_sha256"],scorer=plan["scorer"],settings=plan["settings"],ordinary_deployment=True,
        fresh_arms=["physical"] if fresh else [],packed=packed,sources=evidence,reused=sources),immutable=True)
    run=digest(ex)
    complete=OUT/"completion.json"
    clockpath=OUT/"latency.json"
    deploy=None
    if not complete.exists() and (fresh or (clock is None and not clockpath.exists())):
        line.parent.runtime()
        if (peer.grid.bind(read(peer.grid.OUT/"protocol.json"))!=read(peer.full.OUT/"protocol.json")["spec"]["grid_implementation"]
                or peer.grid.complete_references(rows)!=plan["references"]):
            raise ValueError("Native code or reference image archive changed")
        deploy=peer.grid.Deployment({k:weights[aliases[k]] for k in pts},mixed=True)
    if fresh:
        banks["physical"],sources["physical"]=own_features(rows,run,plan["scorer"],deploy)
    if clock is None:
        names=list(peer.ROLES)+([OTHER] if distinct_other else [])
        if deploy is None and not clockpath.exists():
            raise ValueError("Missing published line-final co-timing")
        secs=peer.grid.benchmark(OUT,deploy,rows,names,run)
        clock=dict(path=str(clockpath.relative_to(ROOT)),sha256=digest(clockpath),run=run,arms={a:a for a in names},
                   median_seconds=secs,reused=False)
    if other and not distinct_other:
        clock=dict(clock,arms=dict(clock["arms"],**{OTHER:clock["arms"]["physical"]}),
                         median_seconds=dict(clock["median_seconds"],**{OTHER:clock["median_seconds"]["physical"]}))
    report=OUT/"confirmation.json"
    details=dict(n=len(rows),run=run,protocol=digest(OUT/"protocol.json"),selection=digest(OUT/"selection.json"),
                 policy=LINE,gains=d["gains"],packed=packed,other_finalist=other,sources=sources,labels=plan["groups"],
                 new_images=len(rows) if fresh else 0,reused_candidate_images=0 if fresh else len(rows),
                 reused_grid_control_images=3*len(rows),reference_sha256=sources["reference"]["archive"],timing=clock)
    if complete.exists():
        end=read(complete)
        if (end.get("confirmation_sha256")!=digest(report) or end.get("latency_sha256")!=clock["sha256"]
                or any(read(report)[k]!=v for k,v in details.items())):
            raise ValueError("Published final5000 result changed")
        return
    measured=peer.summary(banks,scores,line.parent.groups(rows))
    if other:
        curve=[v["physical"] for v in (measured["scores"],*measured["deleted_scores"])]
        measured["contrasts"]["physical_minus_"+OTHER]=contrast(curve,other["scores"])
        for dst,src in zip((measured["scores"],*measured["deleted_scores"]),other["scores"],strict=True):
            dst[OTHER]=src
    line.poll.store_result(report,dict(**details,**measured))
    record(complete,dict(status="measured",n=len(rows),run=run,protocol_sha256=details["protocol"],
        selection_sha256=details["selection"],confirmation_sha256=digest(report),latency_sha256=clock["sha256"],
        new_images=details["new_images"]),immutable=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("register","select","evaluate"))
    stage=p.parse_args().stage
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/".lock").open("a+b") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan,spec,panels,rows=register()
        impl=bound()
        if stage!="register":
            d=select(spec,panels,impl,create=stage=="select")
            if stage=="evaluate":
                evaluate(plan,spec,panels,rows,d)


if __name__=="__main__":
    main()
