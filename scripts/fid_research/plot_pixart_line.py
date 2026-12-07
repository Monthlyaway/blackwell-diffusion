"""Publish verified training progress, ordinary FID400 and the conditional line-search FID5000."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import pixart_line_final5000 as final
import pixart_physical_line_search as line
from plot_pixart_physical_final import CONTROL_NAMES, METHOD_NAMES

PANEL="pixart_line400"
FINAL="pixart_line5000"
TITLES={PANEL:"PixArt-Σ · adaptive physical FID line search · ordinary FID400",
        FINAL:"PixArt-Σ · adaptive physical FID line search · final MJHQ5000"}
NAMES={line.LINE:"FID line search",line.PRIOR:"Prior poll",line.FD:"FID secant",line.CENTER:"Grid center"}
STYLES={line.LINE:"terminal",line.PRIOR:"local",line.FD:"stable",line.CENTER:"gain",
        final.BASE:"svd",final.MIXED:"local",final.OTHER:"stable","physical":"terminal"}


@contextmanager
def archived():
    """Replay producer checks as readers: every requested metadata write must already be exact."""
    def frozen(path,obj,immutable=False):
        if not path.is_file() or line.read(path)!=obj:
            raise ValueError(f"Missing or changed frozen receipt at {path}")
    def unavailable(*args,**kwargs):
        raise ValueError("A published line-search measurement requires missing generation artifacts")
    benchmark=line.grid.benchmark
    def recorded_clock(folder,deployment,rows,arms,run):
        if deployment is not None or not (folder/"latency.json").is_file():
            raise ValueError("Missing archived line-search timing")
        return benchmark(folder,None,rows,arms,run)
    with ExitStack() as stack:
        for module in (line,line.parent,line.fd,line.poll,line.poll.ev,final,final.peer,final.peer.full,final.peer.previous,line.grid):
            stack.enter_context(patch.object(module,"record",frozen))
        stack.enter_context(patch.object(line.grid,"benchmark",recorded_clock))
        for module,key in ((line.parent,"runtime"),(line.grid,"Deployment"),(line,"save_tensors"),
                           (line.grid,"cache_features"),(line.grid,"ImageEvaluator")):
            stack.enter_context(patch.object(module,key,unavailable))
        yield


def prompt_length_note(plot,points):
    root=line.OUT.parent/"prompt_gain_fid_v1"
    sel,done,clock=[root/(s+".json") for s in ("selection","validation","latency")]
    if not all(f.is_file() for f in (sel,done,clock)):
        return None
    fit,held,t=map(plot.read,(sel,done,clock))
    policy=t["roles"]["policy"]
    before=[r for r in points if r["protocol"]=="pixart_masked_kv800" and r["method"]==policy]
    fids=[q["fid"] for q in fit["queries"] if q["policy"]["short"]!=q["policy"]["long"]]
    plot.require(len(before)==1 and fit["n"]==200 and held["n"]==800 and
        fit["policy"]==held["policy"]==t["policy"]==dict(short=policy,long=policy,max_short_words=None) and
        fit["fid"]==fit["static_fid"][policy] and fit["fid"]<min(fids) and held["counts"]=={policy:800} and
        t["selection_sha256"]==held["selection_sha256"]==plot.digest(sel) and t["validation_sha256"]==plot.digest(done) and
        t["status"]=="measured_static_alias" and held["new_images"]==t["new_timed_calls"]==0 and
        before[0]["timing_sha256"]==t["timing_sha256"]==plot.digest(plot.ROOT/t["timing_path"]) and
        t["median_seconds"]["policy"]==before[0]["seconds"] and abs(held["fid"]-before[0]["fid"])<1e-7,
        "Prompt-length policy differs from the published static deployment")
    return (f"Across 200 training images, the best prompt-length rule scored {min(fids):.4f} versus "
            f"{fit['fid']:.4f} for static half-strength K/V, so the policy inherited the existing FID800 "
            f"({held['fid']:.4f}) and timing ({before[0]['seconds']:.4f} s/image).")


def emit(plot,result,rows,labels,roles,sources,weights,timing,data,manifest,score_path,selection,protocol,points,intervals):
    clock=line.parent.ROOT/timing["path"]
    raw=plot.read(clock)
    plot.require(plot.digest(clock)==timing["sha256"],"Line-search latency archive changed")
    names,styles,stats=data
    for arm in dict.fromkeys(roles.values()):
        role=next(k for k,a in roles.items() if a==arm)
        same=[k for k,a in roles.items() if a==arm]
        alias=timing["arm"][role]
        nproj=224 if role==final.MIXED else 280
        name=names[role]
        plot.require(raw["median_seconds"][alias]==timing["seconds"][role] and
                     all(timing["arm"][a]==alias and timing["seconds"][a]==timing["seconds"][role] for a in same),
                     "Line-search role mapping differs from its measured timing")
        source=sources[role]
        obj=plot.Arm(line.parent.ROOT/source["path"],source["archive"],result["scores"][role]["fid"],
            dict(samples=raw["samples"][alias],median_seconds=raw["median_seconds"][alias]),
            dict(trajectory="ordinary",packed_sha256=weights.get(role),feature_path=source["path"],
                 timing_scope=timing["scope"],timing_session=timing["session"],**stats),
            same,arm,name,styles[role])
        row=plot.development_row("pixart",protocol,obj,len(rows),[r["id"] for r in rows],manifest,20,score_path,clock,selection)
        points.append(dict(row,native_projection_count=nproj,total_projection_count=280))
    for ctrl,rec in labels.items():
        intervals.append(dict(model="pixart",protocol=protocol,contrast=rec["name"],candidate=roles[rec["candidate"]],
            baseline=roles[ctrl],primary=rec["primary"],difference=rec["delta"],approximate_t95=rec["ci"],
            groups=10,group_hash=rec["groups"],source=plot.rel(score_path),source_sha256=plot.digest(score_path),
            speedup_vs_control=timing["seconds"][ctrl]/timing["seconds"][rec["candidate"]]))


def fit_progress(plot):
    """Replay the scored prefix of a running fit without opening the next generation."""
    folder=line.OUT/"fit"
    markers=set(folder.glob("trial_*/score.json"))
    if not markers:
        return None
    spec,panels=line.load()
    observed=[]
    walk=line.walk
    class EndOfPrefix(Exception):
        pass
    def active(center,start,loss,initial,measure):
        signatures=plot.read(folder/"execution.json")["physical"]
        seen=set(plot.read(line.poll.OUT/"fit.json")["physical"].values())
        incumbent=initial
        def verify(point,idx,kind):
            nonlocal incumbent
            signature=signatures[line.gain_name(point)]
            marker=folder/f"trial_{idx:02d}"/"score.json"
            reused=signature in seen
            if not reused and marker not in markers:
                raise EndOfPrefix
            value=measure(point,idx,kind)
            observed.append(dict(point=point,kind=kind,fid=value,accepted=value<incumbent,reused=reused,
                                 source=None if reused else plot.rel(marker),sha256=None if reused else plot.digest(marker)))
            seen.add(signature)
            incumbent=min(incumbent,value)
            return value
        walk(center,start,loss,initial,verify)
        raise EndOfPrefix
    with archived(),patch.object(line,"walk",active):
        impl=line.bind(line.register(spec))
        try:
            line.fit(spec,panels["fit"],impl)
        except EndOfPrefix:
            pass
    plot.require({plot.rel(p) for p in markers}=={v["source"] for v in observed if not v["reused"]},
                 "Line-search score receipt lies outside the observed training trajectory")
    return dict(fit_progress=dict(fit_n=len(panels["fit"]),proposals=observed))


def collect400(plot,points,intervals,pending):
    root=line.OUT
    fit=root/"fit.json"
    search=root/"search/selection.json"
    done=root/"confirm/completion.json"
    def wait(path):
        pending.append(dict(model="pixart",study=root.name,missing=[plot.rel(path)]))
    if not fit.exists():
        plot.require(not search.exists() and not done.exists(),"Missing adaptive line fit")
        wait(fit)
        return fit_progress(plot)
    spec,panels=line.load()
    with archived():
        impl=line.bind(line.register(spec))
        line.fit(spec,panels["fit"],impl)
        f=line.validated_fit(impl)
        audit=dict(fit={k:f[k] for k in ("fit_n","real_n","center_fid","prior_fid","prior_gains","gains","fid","physical",
                    "stop_reason","proposals","observations","new_images","reverse_sweeps","packed_sha256")},
                   fit_source=plot.rel(fit),fit_sha256=plot.digest(fit))
        if not search.exists():
            plot.require(not done.exists(),"Missing prospective line FID100 selection")
            wait(search)
            return audit
        line.evaluate("search",spec,panels["search"],impl)
        s=plot.read(search)
        audit["search"]=dict(source=plot.rel(search),sha256=plot.digest(search),n=s["n"],winner=s["winner"],gains=s["gains"],
            fid={a:v["fid"] for a,v in s["scores"].items()},physical=s["physical"],new_images=s["new_images"])
        if not done.exists():
            wait(done)
            return audit
        rows=panels["confirm"]
        line.evaluate("confirm",spec,rows,impl)
    end=plot.read(done)
    timing=end["timing"]
    prior=(line.PRIOR,line.CENTER,line.FD)
    physical=end["physical"]
    aliases=[a for a in prior if physical[a]==physical[line.LINE]]
    novel=not aliases and bool(end["new_images"] or timing["new_timed_calls"])
    reps={}
    roles={a:reps.setdefault(physical[a],a) for a in (line.LINE,*prior)}
    labels={}
    group=line.objhash(line.groups(rows).tolist())
    for k,v in end["contrasts"].items():
        labels[k]=dict(name="line_minus_"+k,candidate=line.LINE,primary=k==line.PRIOR,delta=v["full"]["delta"]["fid"],
                       ci=v["intervals"]["fid"]["approximate_t95"],groups=group)
    if novel:
        sources={a:dict(path=s["features"],archive=s["feature_sha256"]) for a,s in end["sources"].items()}
        emit(plot,end,rows,labels,roles,sources,physical,timing,(NAMES,STYLES,dict(reference_sha256=end["reference_sha256"])),
             spec["panels"]["confirm"]["manifest"],done,search,PANEL,points,intervals)
    audit["confirmation"]=dict(source=plot.rel(done),sha256=plot.digest(done),n=end["n"],new_images=end["new_images"],
        physical=physical,aliases=aliases,gains=end["gains"],novel_point=novel,timing=timing,
        fid={a:v["fid"] for a,v in end["scores"].items()},contrasts=labels,sources=end["sources"],reference_sha256=end["reference_sha256"])
    return audit


def checked_decision(plot,spec,panels,impl,ordinary):
    d=final.select(spec,panels,impl,create=False)
    q=ordinary["confirmation"]
    base_path=line.parent.OUT/"confirm/completion.json"
    baseline=plot.read(base_path)
    base_role=baseline["roles"][final.BASE]
    physical={final.BASE:[0.,0.],final.CENTER:spec["center"],"physical":q["gains"]}
    _,_,packed=line.parent.packed_weights(physical)
    controls={final.BASE:packed[final.BASE],final.CENTER:packed[final.CENTER],line.PRIOR:q["physical"][line.PRIOR],
              "prior_fid40_endpoint":plot.read(line.poll.OUT/"fit.json")["winner_physical"]}
    fid={k:q["fid"][k] for k in (line.LINE,final.CENTER,line.PRIOR)}
    fid[final.BASE]=baseline["scores"][base_role]["fid"]
    t=q["timing"]
    status,aliases=final.gate(q["physical"][line.LINE],controls,fid,t["seconds"])
    paths=[line.OUT/k for k in ("fit.json","search/execution.json","search/selection.json","confirm/execution.json","confirm/completion.json")]
    paths.extend((base_path,line.parent.ROOT/t["path"],line.poll.OUT/"fit.json",line.poll.OUT/"confirm/completion.json"))
    plot.require(d["status"]==status and d["aliases"]==aliases and d["packed"]==packed and d["compared_physical"]==controls and
                 d["sources"]==final.peer.lock_files(paths) and packed["physical"]==q["physical"][line.LINE] and
                 packed[final.CENTER]==q["physical"][line.CENTER] and
                 abs(q["fid"][final.CENTER]-baseline["scores"][baseline["roles"][final.CENTER]]["fid"])<=1e-7 and
                 d["gains"]==q["gains"] and d["fid400"]==fid and d["seconds400"]==t["seconds"] and
                 d["reference400"]==q["reference_sha256"]==baseline["feature_sha256"]["reference"] and
                 d["search_winner"]==ordinary["search"]["winner"] and d["matched_timing"]=={k:t[k] for k in ("path","sha256","session")},
                 "Line-final promotion differs from verified ordinary FID400")
    return d


def final_report(plot,metrics,plan,spec,panels,rows,d,done):
    # The completed-run branch of the producer verifies every generation, reference and timing binding.
    # Retain its reopened banks for an independent check of FID and all ten paired deletions.
    original=final.compare_peer
    inputs={}
    def capture(*args):
        result=original(*args)
        inputs.update(banks=result[0],reuse=result[1],sources=result[2],other=result[-1])
        return result
    with patch.object(final,"compare_peer",capture):
        final.evaluate(plan,spec,panels,rows,d)
    f=plot.read(done)
    report=final.OUT/"confirmation.json"
    end=plot.read(report)
    labels=line.groups(rows)
    centers=inputs["banks"]
    sources=inputs["sources"]
    ids=line.objhash([r["id"] for r in rows])
    plot.require(plan["n"]==end["n"]==f["n"]==len(rows)==5000 and ids==plan["ids"] and
                 line.objhash(labels.tolist())==plan["groups"]==end["labels"] and f["status"]=="measured" and
                 f["run"]==end["run"]==plot.digest(final.OUT/"execution.json") and
                 f["protocol_sha256"]==end["protocol"]==plot.digest(final.OUT/"protocol.json") and
                 f["selection_sha256"]==end["selection"]==plot.digest(final.OUT/"selection.json") and
                 f["new_images"]==end["new_images"] and f["confirmation_sha256"]==plot.digest(report) and
                 f["latency_sha256"]==end["timing"]["sha256"],"Mismatched completed line-final inference and FID sources")
    other=inputs["other"]
    key="/".join(["line-final5000",plan["groups"],*[sources[a]["archive"] for a in ("reference",*final.peer.ROLES)],
                  plot.digest(final.peer.previous.OUT/"confirmation.json"),
                  plot.digest(final.peer.OUT/"confirmation.json") if other else "no_other",
                  plot.digest(final.peer.full.OUT/"confirmation.json") if "physical" in inputs["reuse"] and not other else "own_or_peer"])
    if key not in metrics.values:
        measured=final.peer.summary(centers,inputs["reuse"],labels)
        if other:
            curve=[a["physical"] for a in [measured["scores"],*measured["deleted_scores"]]]
            measured["contrasts"]["physical_minus_"+final.OTHER]=final.contrast(curve,other["scores"])
            for dst,x in zip([measured["scores"],*measured["deleted_scores"]],other["scores"],strict=True):
                dst[final.OTHER]=x
        metrics.values[key]=measured
    expected=metrics.values[key]
    line.poll.store_result(report,dict(end,**expected))
    return end


def collect5000(plot,metrics,ordinary,points,intervals,pending,rejected):
    root=final.OUT
    done=root/"completion.json"
    sel=root/"selection.json"
    if not done.exists():
        pending.append(dict(model="pixart",study=root.name,missing=[plot.rel(done if sel.exists() else sel)]))
        return None
    plot.require(ordinary and "confirmation" in ordinary and sel.is_file(),"Line-final lacks FID400 validation")
    with archived():
        plan,spec,panels,rows=final.register()
        impl=final.bound()
        d=checked_decision(plot,spec,panels,impl,ordinary)
        audit=dict(selection=plot.rel(sel),selection_sha256=plot.digest(sel),status=d["status"],aliases=d["aliases"],
                   fid400=d["fid400"],seconds400=d["seconds400"],gains=d["gains"])
        if not d["advance"]:
            plot.require(not any((root/k).exists() for k in ("ordinary","latency.json","execution.json","confirmation.json")),
                         "Unpromoted line-final contains a new measurement")
            rejected.append(dict(model="pixart",study=root.name,status=d["status"],n=0,new_images=0,
                                 source=plot.rel(done),sha256=plot.digest(done)))
            return dict(audit,n=0,new_images=0)
        end=final_report(plot,metrics,plan,spec,panels,rows,d,done)
    clock=end["timing"]
    novel=bool(end["new_images"] or not clock["reused"])
    packed=end["packed"]
    sources=dict(end["sources"])
    roles={a:a for a in final.peer.ROLES}
    names=dict(CONTROL_NAMES,physical="FID line search")
    other=end["other_finalist"]
    if other:
        sources[final.OTHER]=other["source"]
        roles[final.OTHER]="physical" if other["physical"]==packed["physical"] else final.OTHER
        matched=plot.read(final.peer.OUT/"selection.json")["winner"]
        names[final.OTHER]=METHOD_NAMES[matched]
    curve={}
    for v in end["contrasts"].values():
        a,b=v["candidate"],v["control"]
        curve[b]=dict(name="line_minus_"+b,candidate=a,primary=b==final.CENTER,delta=v["delta"],ci=v["approximate_t95"],groups=plan["groups"])
    norm=dict(path=clock["path"],sha256=clock["sha256"],session=clock["run"],arm=clock["arms"],seconds=clock["median_seconds"],
              scope="reused final timing block" if clock["reused"] else "new final timing block")
    if novel:
        emit(plot,end,rows,curve,roles,sources,packed,norm,(names,STYLES,dict(reference_sha256=end["reference_sha256"])),
             plan["final_manifest_sha256"],root/"confirmation.json",sel,FINAL,points,intervals)
    return dict(audit,status="measured",n=len(rows),new_images=end["new_images"],same_existing_measurement=not novel,
                sources=sources,reference_sha256=end["reference_sha256"],timing=clock,packed=packed,
                contrasts=curve,fid={a:v["fid"] for a,v in end["scores"].items()})


def notes(ordinary,terminal,prompt):
    out=[prompt,""] if prompt else []
    def proposals(fit):
        return ", ".join(f"{q['point']} → {q['fid']:.4f} ({'accepted' if q['accepted'] else 'rejected'})" for q in fit["proposals"])
    if ordinary and "fit_progress" in ordinary:
        f=ordinary["fit_progress"]
        out+=[f"The running line search has scored {proposals(f)} on its {f['fit_n']} training prompts. Its fit is still open.",""]
    if ordinary and "fit" in ordinary:
        f=ordinary["fit"]
        out+=[f"The adaptive line started from K/V {f['prior_gains']} at FID40 {f['prior_fid']:.4f}. "
              +(f"On the same 40 training prompts its proposals were {proposals(f)}. " if f["proposals"] else "")
              +f"The fit selected {f['gains']} at FID40 {f['fid']:.4f}, using {f['new_images']} new training images.",""]
    if ordinary and "search" in ordinary:
        s=ordinary["search"]
        out+=[f"On the fixed-order FID100 panel the policy selected {NAMES[s['winner']]} at gains {s['gains']} "
              f"and FID100 {s['fid'][s['winner']]:.4f}.",""]
    if ordinary and "confirmation" in ordinary:
        q=ordinary["confirmation"]
        aliases=", ".join(NAMES[a] for a in q["aliases"])
        t=q["timing"]
        out+=[f"The selected policy measured {q['fid'][line.LINE]:.4f} ordinary FID400 and {t['seconds'][line.LINE]:.3f} s/image "
              f"({t['scope']}). The evaluation generated {q['new_images']} new images."
              +(f" Its checkpoint was identical to {aliases}." if aliases else ""),""]
    if terminal:
        if terminal["status"]!="measured":
            labels=", ".join({**NAMES,**CONTROL_NAMES,"prior_fid40_endpoint":"prior FID40 endpoint"}.get(a,a) for a in terminal["aliases"])
            text=f"The line-final checkpoint matched {labels}" if labels else "The line-search candidate missed the registered final gate"
            out+=[text+" and generated zero FID5000 images.",""]
        else:
            out+=[f"The line-search policy scored {terminal['fid']['physical']:.4f} on 5,000 ordinary prompts at "
                  f"{terminal['timing']['median_seconds']['physical']:.3f} s/image. The run generated "
                  f"{terminal['new_images']} new candidate images."
                  +(" It reused the existing score banks and timing session." if terminal["same_existing_measurement"] else ""),""]
    return out
