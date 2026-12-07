"""Read the local native K/V secant fit, selection and ordinary deployment comparison."""
import numpy as np

import pixart_local_secant_evaluate as ev
import pixart_local_secant_fit as local_fit
from plot_pixart_gated400 import contrast

PANEL = "pixart_local_secant400"
TITLE = "PixArt-Σ · FID gradients through native K/V output rounding"
NAMES = {"local":"Local K/V secant", ev.CENTER:"Grid center", "full":"Full STE", "finite_difference":"FID secant"}
STYLES = {"local":"terminal", ev.CENTER:"gain", "full":"local", "finite_difference":"stable"}


def verify_bound(plot, path, protocol):
    lock = plot.read(path)
    plot.require(lock["protocol"] == plot.digest(protocol) and bool(lock["sources"]) and
                 all(plot.digest(ev.parent.ROOT/k)==h for k,h in lock["sources"].items()),
                 "Changed local secant implementation or protocol")


def direction(plot, rows, spec):
    root = ev.OUT
    fit_path, ex = root/"fit.json", root/"fit_execution.json"
    fit, execution = plot.read(fit_path), plot.read(ex)
    fp, ep = root/"fit_protocol.json", root/"evaluation_protocol.json"
    verify_bound(plot,root/"fit_implementation.json",fp)
    verify_bound(plot,root/"evaluation_implementation.json",ep)
    protocol = plot.read(ep)["design"]
    plan = plot.read(fp)["plan"]
    plot.require(plan["fit_manifest"]==spec["panels"]["fit"]["manifest"] and
                 plan["parent_protocol"]==protocol["parent"]==plot.digest(ev.parent.OUT/"protocol.json") and
                 plan["physical_protocol"]==protocol["finite_difference"]==plot.digest(ev.fd.OUT/"protocol.json") and
                 plan["physical_implementation"]==plot.digest(ev.fd.OUT/"implementation.json") and
                 plan["parent_implementation"]==plot.digest(ev.parent.OUT/"implementation.json") and
                 plan["real_training"]==spec["real2500"] and protocol["fit_protocol"]==plot.digest(fp) and
                 protocol["panels"]==spec["panels"] and protocol["scorer"]==plan["scorer"]==spec["scorer"] and
                 protocol["radii"]==ev.RADII,"Changed local secant panels, reference or scoring policy")
    original, measured, _, _ = local_fit.check_inputs(spec,rows)
    previous = ev.parent.OUT/"fit"
    prior = [previous/"gradients"/(r["filename"]+".json") for r in rows]
    paths = [root/"gradients"/(r["filename"]+".json") for r in rows]
    run = plot.digest(ex)
    plot.require(execution["implementation"]==plot.digest(root/"fit_implementation.json") and
                 execution["physical_fit"]==plot.digest(ev.fd.OUT/"fit/completion.json") and
                 execution["original_fit"]==plot.digest(previous/"completion.json") and
                 execution["features"]==original["features"] and execution["real_features"]==measured["real_features"] and
                 execution["cotangents"]==measured["cotangent_sha256"] and execution["rows"]==[r["id"] for r in rows] and
                 original["per_row_receipts"]==ev.fd.objhash([plot.digest(p) for p in prior]) and
                 fit["per_row_receipts"]==ev.fd.objhash([plot.digest(p) for p in paths]),
                 "Changed image-gradient receipts or center feature panel")
    local = []
    for row,path,old in zip(rows,paths,prior,strict=True):
        entry = plot.read(path)
        plot.require(entry["run"]==run and entry["id"]==row["id"] and entry["original_gradient"]==plot.digest(old),
                     "Mismatched local gradient row")
        local.append(entry["gradient"])
    g = np.sum(local,axis=0).tolist()
    physical, ste = measured["fid_secant"]["components"], original["full_gradient"]
    decision = local_fit.compare_directions(g,physical,ste)
    plot.require(fit["gradient"]==g and fit["original_ste"]==ste and fit["physical"]==physical and
                 fit["run"]==run and fit["n"]==plan["n"]==len(rows)==40 and fit["reference_n"]==2500 and
                 abs(fit["fid"]-original["fid"])<1e-7 and
                 execution["center"]==fit["center"]==protocol["center"]==plan["center"]==spec["center"] and
                 fit["h"]==plan["radius"]==ev.fd.H and fit["new_full_generations"]==0 and
                 all(fit[k]==v for k,v in decision.items()) and ev.decide(fit)==decision["advance"],
                 "Local gradient or FID40 promotion differs from the measured directions")
    return dict(fit_sha256=plot.digest(fit_path), execution_sha256=run, n=fit["n"], reference_n=fit["reference_n"],
                fid=fit["fid"], gradient=g, physical=physical, original_ste=ste, **decision,
                real_features=execution["real_features"], center_features=execution["features"],
                cotangents=execution["cotangents"], per_row_receipts=fit["per_row_receipts"],
                parent_fit_sha256=execution["original_fit"], finite_difference_fit_sha256=execution["physical_fit"],
                source=plot.rel(fit_path))


def stage_measurements(plot, stage, spec, rows, points, expected_roles, selection=None):
    folder=ev.OUT/stage
    ex=folder/"execution.json"
    done=folder/("selection.json" if stage=="search" else "completion.json")
    info, result=plot.read(ex),plot.read(done)
    catalog, ref, ref_hash, controls, peers=ev.peer_banks(stage,spec,rows,info["embeddings"])
    params=dict(points,**controls)
    _, _, hashes=ev.parent.packed_weights(params)
    _, needed=ev.fd.routing(expected_roles,hashes,catalog)
    common=dict(impl=plot.digest(ev.OUT/"evaluation_implementation.json"),fit=plot.digest(ev.OUT/"fit.json"),
                manifest=spec["panels"][stage]["manifest"], stage=stage, points=params,physical=hashes,
                peers=peers,reference_sha256=ref_hash)
    if selection:
        common["selection"]=plot.digest(selection)
    run=plot.digest(ex)
    plot.require(all(info[k]==v and result[k]==v for k,v in common.items()) and info["ordinary"] is (stage=="confirm") and
                 info["generated"]==needed and result["new_images"]==len(needed)*len(rows) and
                 result["n"]==len(rows) and result["status"]=="measured" and result["run"]==run and
                 set(result["scores"])==set(result["sources"])==set(expected_roles),
                 "Changed frozen local candidate, reference or measurement run")
    if needed:
        generated,receipt=ev.grid.measure(folder,rows,needed,run,spec["scorer"],deployment=None)
        for arm in needed:
            catalog[hashes[arm]]=(generated[arm],folder,arm,receipt["feature_sha256"][arm])
    matrices={}
    for arm in expected_roles:
        matrix,src,alias,archive=catalog[hashes[arm]]
        path=src/"features"/(alias+".npz")
        signature=dict(physical=hashes[arm],relative_features=plot.rel(path),feature_sha256=archive)
        scores=plot.fid_terms(matrix,ref)
        plot.require(result["sources"][arm]==signature and scores.keys()==result["scores"][arm].keys() and
                     all(abs(s-result["scores"][arm][k])<1e-7 for k,s in scores.items()),
                     "Local FID or physical feature archive changed for "+arm)
        matrices[arm]=(archive,matrix)
    return result,matrices,(ref_hash,ref)


def collect(plot,metrics,points,intervals,pending,rejected):
    root=ev.OUT
    fit=root/"fit.json"
    sel=root/"search/selection.json"
    done=root/"confirm/completion.json"
    def waiting(path):
        pending.append(dict(model="pixart",study=root.name,missing=[plot.rel(path)]))
    if not fit.exists():
        plot.require(not sel.exists() and not done.exists(),"Missing local FID40 fit producer")
        waiting(fit)
        return None
    spec,panels=ev.load()
    diagnostic=direction(plot,panels["fit"],spec)
    audit=dict(fit=diagnostic)
    params=ev.proposals(spec["center"],diagnostic["gradient"])
    status=None
    if not diagnostic["advance"]:
        status="fit_gate_closed"
    elif not sel.exists():
        plot.require(not done.exists(),"Missing local FID100 search producer")
        waiting(sel)
        return audit
    else:
        labels=[*ev.OPTIONS,"full","finite_difference"]
        search,_,_=stage_measurements(plot,"search",spec,panels["search"],params,labels)
        pick=ev.winner(search["scores"])
        plot.require(search["winner"]==pick and search["gains"]==params[pick],"Local FID100 winner changed")
        audit["search"]=dict(n=search["n"], source=plot.rel(sel),sha256=plot.digest(sel),winner=pick,
                             gains=search["gains"],fid={a:v["fid"] for a,v in search["scores"].items()},
                             physical=search["physical"],sources=search["sources"],reference_sha256=search["reference_sha256"])
        if pick==ev.CENTER:
            status="center_won_search"
        else:
            params["local"]=params[pick]
    if status:
        for path,stage in ((sel,"search"),(done,"confirm")):
            if path.exists() and (status=="fit_gate_closed" or stage=="confirm"):
                expected=dict(fit=plot.digest(fit),impl=plot.digest(root/"evaluation_implementation.json"),
                              stage=stage,manifest=spec["panels"][stage]["manifest"],status=status,n=0,new_images=0)
                if status=="center_won_search":
                    expected["selection"]=plot.digest(sel)
                plot.require(plot.read(path)==expected,"Closed local gate has conflicting evaluation receipt")
        source=done if done.exists() else (fit if status=="fit_gate_closed" else sel)
        rejected.append(dict(model="pixart",study=root.name,status=status,n=0,source=plot.rel(source),
                             sha256=plot.digest(source),completion_recorded=done.exists()))
        audit.update(status=status,ordinary_n=0)
        return audit
    if not done.exists():
        waiting(done)
        return audit
    rows=panels["confirm"]
    labels=["local",*ev.CONTROLS]
    result,banks,reference=stage_measurements(plot,"confirm",spec,rows,params,labels,sel)
    representatives={}
    for a in labels:
        representatives.setdefault(result["physical"][a],a)
    roles={a:representatives[result["physical"][a]] for a in labels}
    clock=done.parent/"latency.json"
    timing=plot.read(clock)
    arms=list(representatives.values())
    ev.grid.validate_timing(timing,arms,rows,result["run"],ev.grid.timing_order(rows,arms))
    plot.require(result["latency_sha256"]==plot.digest(clock) and set(result["contrasts"])==set(ev.CONTROLS) and
                 result["seconds"]=={a:timing["median_seconds"][roles[a]] for a in labels},
                 "Changed local co-timed ordinary latency or comparisons")
    for arm in arms:
        same=[k for k in labels if roles[k]==arm]
        source=result["sources"][arm]
        data=dict(trajectory="ordinary",gains=result["points"][arm],packed_sha256=result["physical"][arm],
                  feature_source=source["relative_features"],timing_session=result["run"],native_projections=280,total_projections=280)
        short={"local":"Local K/V",ev.CENTER:"Center","full":"STE","finite_difference":"FD"}
        label=NAMES[arm] if len(same)==1 else " = ".join(short[k] for k in same)
        obj=plot.Arm(ev.parent.ROOT/source["relative_features"],banks[arm][0],result["scores"][arm]["fid"],
            dict(samples=timing["samples"][arm],median_seconds=timing["median_seconds"][arm]),
            data,same,arm,label,STYLES[arm])
        entry=plot.development_row("pixart",PANEL,obj,len(rows),[r["id"] for r in rows],spec["panels"]["confirm"]["manifest"],
                                  20,done,clock,sel)
        points.append(dict(entry,native_projection_count=280,total_projection_count=280))
    group=ev.groups(rows)
    for ctrl in ev.CONTROLS:
        entry=contrast(plot,metrics,PANEL,"local_minus_"+ctrl,roles["local"],roles[ctrl],banks["local"],banks[ctrl],
                       reference,group,result["contrasts"][ctrl],done,False)
        intervals.append(dict(entry,speedup_vs_control=result["seconds"][ctrl]/result["seconds"]["local"]))
    audit.update(status="measured",ordinary_n=len(rows),confirmation_sha256=plot.digest(done),
                 feature_sources=result["sources"],reference_sha256=result["reference_sha256"],timing_sha256=plot.digest(clock))
    return audit


def notes(audit):
    if audit is None:
        return []
    fit=audit["fit"]
    def fmt(x):
        return "undefined (zero vector)" if x is None else f"{x:+.4f}"
    paragraph=(f"The local K/V output secant and original full STE used the same FID40 loss ({fit['fid']:.4f}) "
        f"and 2,500 real training images. Their cosines to the measured physical FID40 central difference were "
        f"{fmt(fit['local_vs_physical'])} and {fmt(fit['original_vs_physical'])}, respectively.")
    status=audit.get("status")
    if status=="fit_gate_closed":
        paragraph+=" The local direction missed the registered cosine criterion. The ordinary FID400 evaluation has n=0."
    elif status=="center_won_search":
        paragraph+=" The grid center won the FID100 step search. The ordinary FID400 evaluation has n=0."
    elif status=="measured":
        paragraph+=" The FID100 winner and its three controls share the ordinary FID400 prompts and interleaved timing session."
    return [paragraph,""]
