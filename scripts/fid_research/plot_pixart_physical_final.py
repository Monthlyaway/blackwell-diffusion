"""Verify the common FID5000 final for physical FID differences, observed endpoints and local K/V secants."""
from collections import Counter
import json

import numpy as np

import pixart_physical_final5000 as final
from plot_pixart_kv_final import PANEL as GRID_PANEL
from plot_pixart_trajectory_final import PANEL as STE_PANEL

PANEL="pixart_physical5000"
TITLE="PixArt-Σ · FID400-selected physical update · final MJHQ5000"
METHOD_NAMES={"physical_fd":"FID secant","observed_poll":"Observed endpoint","local_secant":"Local K/V secant"}
CONTROL_NAMES={final.BASE:"SVD32",final.CENTER:"Grid center",final.MIXED:"BF16 text K/V"}
STYLES={"physical":"stable",final.BASE:"svd",final.CENTER:"gain",final.MIXED:"local"}


def fresh_features(plot,rows,run,scorer):
    folder=final.OUT/"ordinary"
    arm="physical"
    order=final.grid.orders(rows,[arm],"physical-FID/final5000")
    receipts=[]
    images=[]
    for r in rows:
        receipts.append(final.grid.row_images(folder,r,order[r["id"]],run,deployment=None))
        images.append(plot.read(folder/"rows"/(r["filename"]+".json"))["images"][arm])
    path=folder/"features/physical.npz"
    source=dict(path=plot.rel(path),archive=plot.digest(path),generation=run)
    meta=dict(run=run,source=arm,ordered_receipts_sha256=final.parent.objhash(receipts))
    plot.require(plot.read(folder/"feature_receipt.json")==dict(meta,order_sha256=final.parent.objhash(order),source=source),
                 "Published FID5000 candidate feature or capture receipt changed")
    features,_=final.read_feature(path,rows,source["archive"],dict(scorer,**meta,image_hashes=images))
    return features,source


def validated_selection(plot):
    root=final.OUT
    protocol=root/"protocol.json"
    alias=root/"alias_protocol.json"
    impl=root/"implementation.json"
    plot.require(all(p.exists() for p in (protocol,alias,impl)),"Missing registered physical final protocol or source binding")
    # Registrations already exist. Both helpers only read and compare in this branch.
    plan,spec,panels,rows=final.register()
    final.alias_plan()
    bound=plot.read(impl)
    plot.require(bound["protocol"]==plot.digest(protocol) and bound["aliases"]==plot.digest(alias) and bool(bound["sources"]),
                 "Unbound physical-final implementation")
    final.check_sources(bound["sources"])
    chosen=plot.read(root/"selection.json")
    before=final.freeze(plan,spec,panels,plot.digest(impl))
    plot.require(chosen["final_generation_started"] is False and bool(chosen["frozen_utc"]) and
                 {k:v for k,v in chosen.items() if k not in ("final_generation_started","frozen_utc")}==before,
                 "Physical final qualification or alias differs from verified FID400 scores, weights or timing")
    return plan,rows,chosen


def verified_terms(plot,metrics,points,plan,labels,banks,reuse,sources,grid_proof):
    """Use previously verified source scores, and solve once on each missing physical/reference matrix pair."""
    proof=plot.digest(final.previous.OUT/"confirmation.json")
    old={r["method"]:r for r in points if r["model"]=="pixart" and r["protocol"]==GRID_PANEL}
    for a,b in grid_proof["mapping"].items():
        src=sources[a]
        plot.require(b in old and old[b]["score_sha256"]==proof and old[b]["quality_manifest_sha256"]==plan["final_manifest_sha256"]
                     and json.loads(old[b]["parameters_json"])["features_sha256"]==src["archive"]
                     and abs(old[b]["fid"]-reuse[a][0]["fid"])<1e-7,"Grid control differs from its audited FID5000 bank")
    if "physical" in reuse:
        src=sources["physical"]
        full=[r for r in points if r["model"]=="pixart" and r["protocol"]==STE_PANEL and
              r["score_sha256"]==plot.digest(final.full.OUT/"confirmation.json") and
              json.loads(r["parameters_json"])["features_sha256"]==src["archive"]]
        plot.require(len(full)==1 and full[0]["quality_manifest_sha256"]==plan["final_manifest_sha256"] and
                     abs(full[0]["fid"]-reuse["physical"][0]["fid"])<1e-7,"Borrowed final winner lacks matching validated FID")
    key="/".join(["physical-final5000",plan["labels_sha256"],plan["final_manifest_sha256"],proof,
                  *[sources[a]["archive"] for a in ("reference",*final.ROLES)],
                  "with_full_scores" if "physical" in reuse else "score_candidate"])
    if key not in metrics.values:
        metrics.values[key]=final.summary(banks,reuse,labels)
    return metrics.values[key]


def prior_full(plot,points,end,decision,sources,rows,real):
    """Locate an already verified STE comparator measured against the same real-feature archive."""
    if not decision["full_ste_gate"]["advance"]:
        return None,False
    path=final.full.OUT/"confirmation.json"
    old=plot.read(path)
    measured={r["method"]:r for r in points if r["protocol"]==STE_PANEL and r["model"]=="pixart"}
    mapping={"physical":old["roles"]["full"],**{a:old["roles"][a] for a in final.ROLES[1:]}}
    plot.require(all(a in measured and measured[a]["score_sha256"]==plot.digest(path) and
                     json.loads(measured[a]["parameters_json"])["features_sha256"]==old["feature_sha256"][a]
                     for a in mapping.values()),"Missing verified prior full-trajectory FID5000 points")
    if old["feature_sha256"]["reference"]!=sources["reference"]["archive"]:
        oldref=final.full.OUT/"ordinary/features/reference.npz"
        plot.require(old["reuse"]["mode"]=="fresh" and plot.digest(oldref)==old["feature_sha256"]["reference"],
                     "Prior final reference no longer matches its validated archive")
        ids,features,_=plot.feature_data(oldref)
        plot.require(ids.tolist()==[r["id"] for r in rows],"Prior final reference order changed")
        if not np.array_equal(features,real):
            return None,False
    selected=measured[mapping["physical"]]
    duplicate=all(old["feature_sha256"][a]==sources[r]["archive"] and measured[a]["timing_sha256"]==end["timing"]["sha256"]
                  for r,a in mapping.items())
    if duplicate:
        plot.require(final.reuse_candidate(decision["weights_sha256"]["physical"],decision["full_ste_gate"]),
                     "Matched scores/timing but different stored final winner weights")
        return None,True
    occupied=set(decision["weights_sha256"].values())
    if json.loads(selected["parameters_json"])["packed_sha256"] in occupied:
        return None,False
    return dict(method=selected["method"],score_sha256=selected["score_sha256"],timing_sha256=selected["timing_sha256"]),False


def collect(plot,metrics,points,intervals,pending,rejected):
    root=final.OUT
    protocol,sel,done,report,ex=[root/(s+".json") for s in ("protocol","selection","completion","confirmation","execution")]
    if not sel.exists():
        plot.require(not done.exists() and not report.exists(),"Physical final missing its selection")
        pending.append(dict(model="pixart",study=root.name,missing=[plot.rel(sel)]))
        return None
    plan,rows,d=validated_selection(plot)
    audit=dict(selection_sha256=plot.digest(sel),selection=plot.rel(sel),advance=d["advance"],winner=d["winner"],gains=d["gains"],
               ordered_policies=list(final.METHODS),fid400_candidates=d["candidates"],implementation_sha256=d["implementation"],
               protocol_sha256=plot.digest(protocol),alias_rule_sha256=d["alias_rule"])
    if not done.exists():
        pending.append(dict(model="pixart",study=root.name,missing=[plot.rel(done)],selection_sha256=plot.digest(sel)))
        return audit
    completion=plot.read(done)
    if not d["advance"]:
        expected=dict(status="not_advanced",n=0,new_images=0,protocol_sha256=plot.digest(protocol),selection_sha256=plot.digest(sel))
        plot.require(completion==expected and not any(p.exists() for p in (report,ex,root/"latency.json",root/"ordinary")),
                     "Closed gate has unexpected physical FID5000 measurement")
        audit.update(status="not_advanced",n=0,new_images=0)
        rejected.append(dict(model="pixart",study=root.name,status="not_advanced",n=0,source=plot.rel(done),sha256=plot.digest(done)))
        return audit
    labels=final.parent.groups(rows)
    ids=[r["id"] for r in rows]
    plot.require(len(rows)==len(set(ids))==plan["n"]==5000 and plan["final_ids_sha256"]==final.parent.objhash(ids) and
                 plan["final_manifest_sha256"]==plot.digest(final.full.MANIFEST) and plan["labels_sha256"]==final.parent.objhash(labels.tolist())
                 and all(sorted(Counter(r["category"] for r,l in zip(rows,labels,strict=True) if l==g).values())==[50]*10 for g in range(10)),
                 "Final image IDs or stratified FID5000 deletions changed")
    static={final.BASE:[0.,0.],final.CENTER:[.5,.5],"physical":d["gains"]}
    _,aliases,weights=final.parent.packed_weights(static)
    plot.require(weights==d["weights_sha256"] and len(set(aliases.values()))==3,"Physical FID5000 winner or native controls changed")
    banks,reuse,sources,clock,proof=final.final_public(plan,rows,d)
    fresh="physical" not in banks
    run=plot.digest(ex)
    expected=dict(protocol=plot.digest(protocol),selection_sha256=plot.digest(sel),roles=list(final.ROLES),packed=weights,
                  static_gains=static,manifest=plan["final_manifest_sha256"],scorer=plan["scorer"],settings=plan["settings"],
                  sources=proof,reused_banks=sources,new_arms=["physical"] if fresh else [],ordinary_deployment=True,
                  gpu="NVIDIA GeForce RTX 5090")
    plot.require(plot.read(ex)==expected,"Physical FID5000 execution differs from the source checkpoints, controls or reference")
    if fresh:
        banks["physical"],sources["physical"]=fresh_features(plot,rows,run,plan["scorer"])
    if clock is None:
        path=root/"latency.json"
        sample=plot.read(path)
        arms=list(final.ROLES)
        final.grid.validate_timing(sample,arms,rows,run,final.grid.timing_order(rows,arms))
        clock=dict(path=plot.rel(path),sha256=plot.digest(path),run=run,arms=d["roles"],median_seconds=sample["median_seconds"],reused=False)
    else:
        path=final.parent.ROOT/clock["path"]
        sample=plot.read(path)
        plot.require(clock["reused"] is True and plot.digest(path)==clock["sha256"] and
                     clock["median_seconds"]=={a:sample["median_seconds"][b] for a,b in clock["arms"].items()},
                     "Aliased deployment does not match the reused full-trajectory timing block")
    end=plot.read(report)
    context=dict(n=len(rows),run=run,selection_sha256=plot.digest(sel),protocol_sha256=plot.digest(protocol),
        roles=d["roles"],winner=d["winner"],gains=d["gains"],packed_sha256=weights,sources=sources,
        feature_sha256={a:v["archive"] for a,v in sources.items()},timing=clock,median_seconds=clock["median_seconds"],
        new_images=len(rows) if fresh else 0,reused_control_images=3*len(rows),reused_winner_images=0 if fresh else len(rows),
        labels=plan["labels_sha256"])
    expected_done=dict(status="measured",n=len(rows),run=run,protocol_sha256=context["protocol_sha256"],
        selection_sha256=context["selection_sha256"],confirmation_sha256=plot.digest(report),latency_sha256=clock["sha256"],
        new_images=context["new_images"])
    plot.require(completion==expected_done and all(end[k]==v for k,v in context.items()),"Changed final FID5000 candidate, timing or quantities")
    expected=verified_terms(plot,metrics,points,plan,labels,banks,reuse,sources,proof["grid"])
    final.poll.store_result(report,dict(**context,**expected))
    extra,identical=prior_full(plot,points,end,d,sources,rows,banks["reference"])
    names=dict(CONTROL_NAMES)
    names["physical"]=METHOD_NAMES[d["winner"]]
    if not identical:
        for a in final.ROLES:
            src=sources[a]
            arm=clock["arms"][a]
            nproj=224 if a==final.MIXED else 280
            params=dict(trajectory="ordinary",gains=static.get(a),packed_sha256=weights.get(a),feature_path=src["path"],
                reference_features_sha256=sources["reference"]["archive"],generation_session=src["generation"],
                timing_session=clock["run"],timing_reused=clock["reused"],native_projections=nproj,total_projections=280)
            p=plot.Arm(final.parent.ROOT/src["path"],src["archive"],end["scores"][a]["fid"],
                dict(samples=sample["samples"][arm],median_seconds=sample["median_seconds"][arm]),
                params,[a],a,names[a],STYLES[a])
            row=plot.development_row("pixart",PANEL,p,len(rows),ids,plan["final_manifest_sha256"],20,report,path,sel)
            points.append(dict(row,native_projection_count=nproj,total_projection_count=280,
                               main_prior_full=extra if a=="physical" else None))
    group=plan["labels_sha256"]
    contrasts={}
    for k,data in expected["contrasts"].items():
        a,b=data["candidate"],data["control"]
        row=dict(model="pixart",protocol=PANEL,contrast=k,candidate=a,baseline=b,primary=data["primary"],
            difference=data["delta"],approximate_t95=data["approximate_t95"],groups=10,group_hash=group,
            source=plot.rel(report),source_sha256=plot.digest(report),speedup_vs_control=clock["median_seconds"][b]/clock["median_seconds"][a])
        contrasts[k]=row
        if not identical:
            intervals.append(row)
    audit.update(status="measured",n=len(rows),new_images=context["new_images"],weights=weights,
        fid={a:v["fid"] for a,v in end["scores"].items()},sources=sources,timing=clock,contrasts=contrasts,
        confirmation_sha256=plot.digest(report),identical_full_panel=identical,prior_full_comparator=extra)
    return audit


def notes(audit):
    if not audit:
        return []
    if audit.get("status")=="not_advanced":
        return ["None of the three physical-update policies passed its registered FID400 and latency gates. "
                "The independent FID5000 run recorded n=0 and generated zero images.",""]
    if audit.get("status")!="measured":
        return []
    s=audit
    a="physical"
    text=(f"The physical-update final selected {METHOD_NAMES[s['winner']]} at gains {s['gains']} using FID400. "
          f"On 5,000 independent ordinary prompts its FID was {s['fid'][a]:.4f} at {s['timing']['median_seconds'][a]:.3f} s/image. "
          f"The run reused all three grid-control banks and generated {s['new_images']} new candidate images. ")
    text+=("All four score banks and their timing match the verified full-STE final panel." if s["identical_full_panel"]
           else "The published medians come from "+("the earlier full-STE timing session." if s["timing"]["reused"] else "a new interleaved final timing session."))
    if s["prior_full_comparator"]:
        text+=" The main panel also shows the distinct full STE result on the same real feature values with its earlier timing."
    for b in (final.CENTER,final.BASE,final.MIXED):
        diff=s["contrasts"]["physical_minus_"+b]
        lo,hi=diff["approximate_t95"]
        text+=f" Relative to {CONTROL_NAMES[b]}, ΔFID5000 was {diff['difference']:+.4f} [{lo:+.4f}, {hi:+.4f}]."
    return [text,""]
