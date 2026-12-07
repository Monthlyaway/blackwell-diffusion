"""Ordinary SANA K/V FID panels with separate physical checkpoint, feature and timing evidence."""
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np

import sana_centered_key_fid as centered
import sana_masked_kv_final5000 as final
import sana_masked_kv_fid as study

MASKED = "sana_masked_kv400"
CENTERED = "sana_centered_k400"
FINAL = "sana_masked_kv5000"
TITLES = {MASKED:"SANA · mask-aware text K/V correction selected by FID128",
          CENTERED:"SANA · within-prompt-centered K versus the parent FID128 selection",
          FINAL:"SANA · mask-aware text K/V correction on the common final 5,000"}
STUDIES = {MASKED:final.PARENT, CENTERED:centered.OUT, FINAL:final.OUT}


def matching(a,b):
    if isinstance(b, dict):
        return isinstance(a,dict) and set(a)==set(b) and all(matching(a[k],v) for k,v in b.items())
    if isinstance(b, list):
        return isinstance(a,list) and len(a)==len(b) and all(matching(x,y) for x,y in zip(a,b))
    if isinstance(b, float):
        return np.isclose(a,b,rtol=1e-10,atol=1e-7)
    return a==b


def check(ok, message):
    if not ok:
        raise ValueError(message)


def frozen(path, data, *, immutable=False):
    check(path.is_file() and matching(study.read(path),data), "Missing or changed frozen SANA receipt "+str(path))


def publish(plot, panel, cohort, manifest, root, timed, roles, measurements, verified, points, intervals):
    """One marker per physical arm. 'method' points to its name in the actual timed block."""
    selection=root/"selection.json"
    score=root/"confirmation.json"
    clock=study.read(timed)
    expected_order = list(measurements)
    final.validate_timing(clock,expected_order,cohort,verified["clock_run"],final.timing_order(cohort,expected_order))
    check(verified["latency_sha256"]==plot.digest(timed) and
          verified["selection_sha256"]==plot.digest(selection),"Changed plotted timing or selection")
    ids=[r["id"] for r in cohort]
    for method,m in measurements.items():
        aliases=[r for r,v in roles.items() if v==method]
        time=clock["median_seconds"][method]
        check(all(time==verified["times"][r] for r in aliases) and plot.digest(m["path"])==m["feature_sha256"],
              "Plotted SANA arm differs from its timed or scored source")
        arm=plot.Arm(m["path"],m["feature_sha256"],m["fid"],dict(samples=clock["samples"][method],median_seconds=time),
                     dict(gains=m["gains"],packed_sha256=m["physical"],rank=32,native_projections=200,trajectory="ordinary"),
                     aliases,method,m["label"],m["style"])
        point=plot.development_row("sana",panel,arm,len(ids),ids,plot.digest(manifest),20,score,timed,selection)
        points.append(dict(point,feature_path=plot.rel(m["path"]),feature_sha256=m["feature_sha256"]))
    for baseline,stats in verified["contrasts"].items():
        a,b=roles["selected"],roles[baseline]
        delta=measurements[a]["fid"]-measurements[b]["fid"]
        check(abs(stats["delta"]-delta)<1e-7 and len(stats["approximate_t95"])==2, "SANA paired FID orientation differs")
        if a!=b:
            intervals.append(dict(model="sana",protocol=panel,candidate=a,baseline=b,contrast="selected_minus_"+baseline,
                                  primary=baseline=="baseline",difference=delta,approximate_t95=stats["approximate_t95"],groups=10,
                                  group_hash=study.objhash(study.groups(cohort).tolist()),source=plot.rel(score),source_sha256=plot.digest(score)))


def pair400(metrics, banks, physical, a, b, real, group, group_hash, observed):
    key="/".join(("sana-masked-pair400",physical[a],physical[b],real[0],group_hash))
    if key not in metrics.values:
        metrics.values[key]=study.paired_estimates(banks[a],banks[b],real[1],group)
    result=metrics.values[key]
    check(matching(result,observed),"SANA FID400 paired interval differs from matched feature banks")
    return dict(delta=result["full"]["delta"]["fid"],approximate_t95=result["intervals"]["fid"]["approximate_t95"])


def masked(plot,metrics,search,rows,impl,points,intervals):
    root=final.PARENT
    decision=final.freeze(search,rows,impl)
    report=plot.read(root/"confirmation.json")
    roles=decision["roles"]
    arms=list(dict.fromkeys(roles.values()))
    folder=root/"confirm400"
    banks, measured=study.measure(folder,rows,arms,plot.digest(folder/"execution.json"),impl["scorer"])
    h=measured["feature_sha256"]
    a,b=roles["selected"],roles["baseline"]
    group=study.groups(rows)
    delta=pair400(metrics,banks,h,a,b,(h["reference"],banks["reference"]),group,study.objhash(group.tolist()),report["candidate_minus_base"])
    measurements={arm:dict(path=folder/"features"/(arm+".npz"),feature_sha256=h[arm],fid=measured["scores"][arm]["fid"],
                    physical=decision["packed_sha256"][arm],gains=[0,0] if arm==b else decision["gains"],
                    label="SVD32" if arm==b else "FID-selected K/V",style="svd" if arm==b else "gain") for arm in arms}
    verified=dict(clock_run=measured["run"],latency_sha256=report["latency_sha256"],selection_sha256=report["selection_sha256"],
                  times={r:decision["seconds400"][arm] for r,arm in roles.items()},contrasts=dict(baseline=delta))
    publish(plot,MASKED,rows,root/"confirm400.json",root,folder/"latency.json",roles,measurements,verified,points,intervals)
    return decision,banks,measured


def centered_panel(plot,metrics,search,rows,impl,prior,points,intervals):
    root=centered.OUT
    source, base_banks, base_report=prior
    _,_,old,new,other,contract=centered.prepare()
    check(other==impl,"Changed parent source for centered K")
    selection, options, physical=centered.search_fid(search,old,new,impl,contract,verify=True)
    winner=selection["winner"]
    physical=dict(physical,baseline=impl["physical_sha256"][final.BASE])
    options=dict(options,baseline=("parent",study.BASE))
    keys=list(dict.fromkeys(["baseline","parent",winner]))
    unique=centered.new_arms(keys,physical,set())
    score=plot.read(root/"confirmation.json")
    done=plot.read(root/"completion.json")
    old_folder=final.PARENT/"confirm400"
    parent_ex=plot.read(old_folder/"execution.json")
    expected=dict(gpu=parent_ex["gpu"],embeddings_sha256=parent_ex["embeddings_sha256"],references_sha256=parent_ex["references_sha256"],
                  implementation_sha256=plot.digest(root/"fid_protocol.json"),selection_sha256=plot.digest(root/"selection.json"),
                  parent_confirmation_sha256=plot.digest(final.PARENT/"confirmation.json"))
    clock=root/"timing"
    check(plot.read(clock/"execution.json")==dict(expected,arms=unique,physical={k:physical[k] for k in unique}) and
          score["selection_sha256"]==expected["selection_sha256"] and score["parent_confirmation_sha256"]==expected["parent_confirmation_sha256"]
          and done==dict(status="measured",n=len(rows),advance=score["advance"],confirmation_sha256=plot.digest(root/"confirmation.json"),
                         selection_sha256=score["selection_sha256"]), "Centered SANA timing or confirmation source changed")
    banks,scores,proofs={},{},{}
    real=centered.retain(scores,banks,proofs,old_folder,source["packed_sha256"],base_banks,base_report)
    extra=centered.new_arms(keys,physical,scores)
    if extra:
        folder=root/"confirm400"
        ex,fresh,report=centered.execution(folder,"confirm",rows,impl,expected["implementation_sha256"],physical)
        check(all(ex[k]==v for k,v in expected.items()) and ex["arms"]==extra,"Unexpected newly generated centered SANA arm")
        check(np.array_equal(centered.retain(scores,banks,proofs,folder,{a:physical[a] for a in extra},fresh,report),real),
              "Centered SANA reference embeddings differ")
    check(score["n"]==len(rows) and score["selected"]==winner and score["gains"]==selection["gains"]
          and score["roles"]=={a:physical[a] for a in keys} and score["features"]=={a:proofs[physical[a]] for a in keys}
          and final.close_scores(score["scores"],{a:scores[physical[a]] for a in keys})
          and score["new_confirmation_images"]==len(rows)*len(extra), "Centered SANA frozen weights, FID or features differ")
    timing=plot.read(clock/"latency.json")["median_seconds"]
    by_sha={physical[k]:k for k in unique}
    alias={k:by_sha[physical[k]] for k in keys}
    alias["selected"]=alias[winner]
    observed=dict(score["median_seconds"],selected=score["median_seconds"][winner])
    check(all(observed[k]==timing[v] for k,v in alias.items()),"Centered SANA clock aliases changed")
    group=study.groups(rows)
    group_hash=study.objhash(group.tolist())
    check(score["group_assignments_sha256"]==group_hash,"Changed centered SANA paired omissions")
    h={s:p["sha256"] for s,p in proofs.items()}
    deltas={k:pair400(metrics,banks,h,physical[winner],physical[k],(base_report["feature_sha256"]["reference"],real),
            group,group_hash,score["candidate_minus"][k]) for k in ("baseline","parent")}
    advance=(physical[winner] not in {physical["baseline"],physical["parent"]} and deltas["baseline"]["delta"]<0
             and observed["selected"]<=1.05*observed["baseline"])
    check(score["advance"]==advance,"Centered SANA gate differs")
    verified=dict(clock_run=plot.digest(clock/"execution.json"),latency_sha256=score["latency_sha256"],
                  selection_sha256=score["selection_sha256"],times=observed,contrasts=deltas)
    display={"baseline":("SVD32","svd"),"parent":("Masked K/V","gain"),"centered_half":("Centered K, half","stable"),
             "centered_full":("Centered K, full","stable")}
    measurements={a:dict(path=plot.ROOT/proofs[physical[a]]["feature"],feature_sha256=h[physical[a]],fid=scores[physical[a]]["fid"],
                  physical=physical[a],gains=list(options[a][1]),label=display[a][0],style=display[a][1]) for a in unique}
    publish(plot,CENTERED,rows,final.PARENT/"confirm400.json",root,clock/"latency.json",alias,measurements,verified,points,intervals)


def final_panel(plot,metrics,prior,points,intervals,rejected):
    root=final.OUT
    decision=prior[0]
    check(plot.read(root/"selection.json")==decision, "Final SANA selection does not reproduce the FID400 gate")
    done=plot.read(root/"completion.json")
    check(done["selection_sha256"]==plot.digest(root/"selection.json") and done["protocol_sha256"]==plot.digest(root/"protocol.json"),
          "Changed final SANA gate or protocol")
    if not decision["advance"]:
        check(done["status"]=="not_advanced" and done["n"]==0 and not any((root/k).exists() for k in
              ("execution.json","ordinary","confirmation.json","latency.json")), "Invalid closed SANA gate")
        rejected.append(dict(model="sana",study=root.name,status="not_advanced",source=plot.rel(root/"completion.json"),
                             sha256=plot.digest(root/"completion.json")))
        return
    report=plot.read(root/"confirmation.json")
    key="/".join(("sana-masked-final",done["protocol_sha256"],report["ordered_receipts_sha256"],
                  *[report["feature_sha256"][a] for a in ["reference",*decision["roles"].values()]]))
    real_estimates=final.estimates
    def cached(banks,ref,labels,roles):
        if key not in metrics.values:
            metrics.values[key]=real_estimates(banks,ref,labels,roles)
        return metrics.values[key]
    with patch.object(final,"estimates",cached):
        final.run("verify")
    roles=decision["roles"]
    arms=list(roles.values())
    scores=report["scores"]
    measurements={a:dict(path=root/"ordinary/features"/(a+".npz"),feature_sha256=report["feature_sha256"][a],fid=scores[a]["fid"],
                   physical=decision["packed_sha256"][a],gains=[0,0] if a==roles["baseline"] else decision["gains"],
                   label="SVD32" if a==roles["baseline"] else "FID-selected K/V",style="svd" if a==roles["baseline"] else "gain") for a in arms}
    verified=dict(clock_run=report["run"],selection_sha256=report["selection_sha256"],latency_sha256=report["latency_sha256"],
                  times={r:report["median_seconds"][a] for r,a in roles.items()},contrasts=dict(baseline=report["contrasts"]["selected_minus_baseline"]))
    publish(plot,FINAL,final.final_rows(),final.MANIFEST,root,root/"latency.json",roles,measurements,verified,points,intervals)


def collect(plot,metrics,points,intervals,pending,rejected):
    ready={}
    for panel,root in STUDIES.items():
        marker=root/"completion.json"
        ready[panel]=marker.is_file()
        if not ready[panel]:
            pending.append(dict(model="sana",study=root.name,missing=[plot.rel(marker)]))
    if not any(ready.values()):
        return
    check(ready[MASKED], "A completed child SANA panel requires the measured parent")
    with ExitStack() as stack:
        for module in (study,centered,final):
            stack.enter_context(patch.object(module,"record",frozen))
        _,search,rows,_,impl=study.prepare()
        prior=masked(plot,metrics,search,rows,impl,points,intervals)
        if ready[CENTERED]:
            centered_panel(plot,metrics,search,rows,impl,prior,points,intervals)
        if ready[FINAL]:
            final_panel(plot,metrics,prior,points,intervals,rejected)
