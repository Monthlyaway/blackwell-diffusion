"""Read pooled training objectives and their separately measured ordinary deployment panels."""
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import flux_dev_pooled_fid as dev
import pixart_pooled_physical_fid as pix
import plot_pixart_line as line_plot

PIXART="pixart_pooled400"
DEV="flux_dev_pooled256"
TITLES={PIXART:"PixArt-Σ · pooled FID140 selection · ordinary FID400",
        DEV:"FLUX.1-dev · pooled FID256 selection · ordinary FID256"}
NAMES={PIXART:{pix.POOL:"Pooled FID pick",pix.LINE:"FID line search",pix.PRIOR:"Prior poll",
               pix.CENTER:"Grid center",pix.BASE:"SVD32"},
       DEV:{dev.POOLED:"Pooled FID pick",dev.UNIT:"Official NVFP4",dev.MATCHED:"Matched FID pick"}}


@contextmanager
def archived():
    def check(path,content,*,immutable=False):
        if not path.is_file() or dev.read(path)!=content:
            raise ValueError(f"Missing or different pooled study receipt at {path}")
    with ExitStack() as stack:
        stack.enter_context(line_plot.archived())
        for module,name in ((pix,"record"),(dev,"save"),(dev.panel,"save")):
            stack.enter_context(patch.object(module,name,check))
        stack.enter_context(patch.object(dev,"NativeGains",side_effect=ValueError("Missing measured FLUX.1-dev artifacts")))
        yield


def snapshot(plot,path,keys):
    receipt=plot.read(path)
    return dict(source=plot.rel(path),sha256=plot.digest(path),**{k:receipt[k] for k in keys})


def waiting(plot,model,root,path,pending):
    pending.append(dict(model=model,study=root.name,missing=[plot.rel(path)]))


def collect_pixart(plot,points,intervals,pending):
    root=pix.OUT
    sel=root/"selection.json"
    done=root/"confirm/completion.json"
    if not sel.is_file():
        plot.require(not done.exists(),"Missing pooled FID140 selection before ordinary FID400")
        waiting(plot,"pixart",root,sel,pending)
        return None
    has_confirmation=done.is_file()
    with archived():
        spec,panels=pix.register()
        impl=pix.bind()
        if has_confirmation:
            pix.confirm(spec,panels,impl)  # also verifies the selection, reference and all physical archives
        else:
            pix.select(spec,panels,impl)
    selection=snapshot(plot,sel,("n","n40","n100","real_n","winner","gains","fid","new_images","reused_images",
                                 "physical","scores","selected_physical","unpooled_winner","real_features","sources"))
    audit=dict(selection=selection)
    if not has_confirmation:
        waiting(plot,"pixart",root,done,pending)
        return audit
    result=plot.read(done)
    rows=panels["confirm"]
    roles=result["roles"]
    timer=result["timing"]
    fresh=bool(result["new_images"] or not timer["reused"])
    audit["confirmation"]=dict(snapshot(plot,done,("n","scores","physical","points","sources","reference_sha256","new_images","timing",
                                                  "contrasts","roles")),novel_point=fresh,
                               aliases=[a for a in pix.ROLES if a!=pix.POOL and roles[a]==roles[pix.POOL]])
    if fresh:
        group=pix.line.objhash(pix.parent.groups(rows).tolist())
        contrasts={a:dict(name="pooled_minus_"+a,candidate=pix.POOL,primary=a==pix.LINE,delta=v["full"]["delta"]["fid"],
                     ci=v["intervals"]["fid"]["approximate_t95"],groups=group) for a,v in result["contrasts"].items()}
        sources={a:dict(path=v["features"],archive=v["feature_sha256"]) for a,v in result["sources"].items()}
        styles=dict(line_plot.STYLES,**{pix.POOL:"gain",pix.BASE:"svd",pix.CENTER:"stable"})
        scope="reused joint timing session" if timer["reused"] else "new joint timing session"
        line_plot.emit(plot,result,rows,contrasts,roles,sources,result["physical"],dict(timer,scope=scope),
                       (NAMES[PIXART],styles,dict(reference_sha256=result["reference_sha256"])),
                       spec["panels"]["confirm"]["manifest"],done,sel,PIXART,points,intervals)
    return audit


def collect_dev(plot,points,intervals,pending):
    root=dev.OUT
    screen,sel,done=[root/(k+".json") for k in ("challenger","selection","completion")]
    if not screen.is_file():
        plot.require(not sel.exists() and not done.exists(),"Missing FID128 challenger before a pooled result")
        waiting(plot,"flux_dev",root,screen,pending)
        return None
    has_selection=sel.is_file()
    has_confirmation=done.is_file()
    plot.require(has_selection or not has_confirmation,"Missing pooled FLUX.1-dev selection before confirmation")
    with archived():
        impl=dev.bind()
        if has_confirmation:
            dev.confirm(impl)  # traverses the frozen fit and verified nine-arm screen once
        elif has_selection:
            dev.fit(impl)
        else:
            dev.screening.screen()
    audit=dict(screen=snapshot(plot,screen,("n","reference_n","points","challenger","lowest_with_unit","matched_winner",
                                            "real2500","new_images")))
    if not has_selection:
        waiting(plot,"flux_dev",root,sel,pending)
        return audit
    audit["selection"]=snapshot(plot,sel,("n","real_n","scores","gains","winner","points","new_images","manifest","challenger"))
    if not has_confirmation:
        waiting(plot,"flux_dev",root,done,pending)
        return audit
    result=plot.read(done)
    fresh=bool(result["new_images"] or not result["reused_latency"])
    audit["confirmation"]=dict(snapshot(plot,done,("n","scores","points","sources","reference","new_images","reused_latency",
                "clock","clock_sha256","median_seconds","contrasts")),novel_point=fresh,
                aliases=[a for a in (dev.UNIT,dev.MATCHED) if result["points"][a]==result["points"][dev.POOLED]])
    if not fresh:
        return audit
    design=plot.read(dev.SOURCE/"design.json")
    manifest=Path(design["confirm"]["path"])
    rows=plot.read(manifest)[:256]
    plot.require(len(rows)==result["n"]==256 and plot.digest(manifest)==design["confirm"]["sha256"] and
                 design["steps"]==50 and design["resolution"]==1024,"Mismatched ordinary dev FID256 panel")
    clock=plot.ROOT/result["clock"]
    raw=plot.read(clock)
    plot.require(not result["reused_latency"] and plot.digest(clock)==result["clock_sha256"],"Missing joint dev timing")
    reps={}
    roles={a:reps.setdefault(tuple(p),a) for a,p in result["points"].items()}
    styles={dev.POOLED:"gain",dev.MATCHED:"local",dev.UNIT:"official"}
    for role in dict.fromkeys(roles.values()):
        src=result["sources"][role]
        same=[a for a,b in roles.items() if b==role]
        plot.require(all(raw["median_seconds"][role]==result["median_seconds"][a] for a in same),"Dev median differs from its role")
        arm=plot.Arm(plot.ROOT/src["path"],src["sha256"],result["scores"][role],
                     dict(samples=raw["samples"][role],median_seconds=raw["median_seconds"][role]),
                     dict(gains=result["points"][role],trajectory="ordinary",feature_path=src["path"],
                          reference_sha256=result["reference"],timing_session=raw["run"]),
                     same,role,NAMES[DEV][role],styles[role])
        points.append(plot.development_row("flux_dev",DEV,arm,len(rows),[r["id"] for r in rows],design["confirm"]["sha256"],
                                           design["steps"],done,clock,sel))
    for role,v in result["contrasts"].items():
        intervals.append(dict(model="flux_dev",protocol=DEV,contrast="pooled_minus_"+role,candidate=roles[dev.POOLED],
            baseline=roles[role],primary=role==dev.UNIT,difference=v["full"]["difference"],approximate_t95=v["approximate_t95"],
            groups=v["groups"],group_hash=pix.line.objhash(v["omitted_indices"]),source=plot.rel(done),source_sha256=plot.digest(done)))
    return audit


def notes(pixart,flux):
    out=[]
    if pixart:
        s=pixart["selection"]
        out+=[f"PixArt pooled the same 40 fit and 100 search outputs for each eligible checkpoint against 2,500 real images. "
              f"{NAMES[PIXART][s['winner']]} at gains {s['gains']} won training FID140 with {s['fid']:.4f} and zero new training images.",""]
    elif (pix.OUT/"protocol.json").is_file():
        plan=pix.read(pix.OUT/"protocol.json")["plan"]
        out+=[f"PixArt registered a training FID on {plan['fit_n']} fit and {plan['query_n']} search images per checkpoint "
              f"against {plan['real_n']:,} real images, followed by a separate ordinary FID{plan['confirm_n']} evaluation.",""]
    if flux:
        screen=flux["screen"]
        unit=screen["points"][0]
        q=next(v for v in screen["points"] if v["gains"]==screen["challenger"])
        text=(f"Across nine FLUX.1-dev settings on 128 training prompts, gains {q['gains']} scored {q['fid128_real2500']:.4f} "
              f"against 2,500 real images versus {unit['fid128_real2500']:.4f} for official unit gains. With the 128 matched "
              f"references the same settings scored {q['fid128_matched']:.4f} and {unit['fid128_matched']:.4f}.")
        if "selection" in flux:
            s=flux["selection"]
            text+=f" After pooling two disjoint sets of 128 training outputs, gains {s['gains']} won at FID256 {s['scores'][s['winner']]['pooled']:.4f}."
        out += [text,""]
    for study,model,role,protocol in ((pixart,"PixArt",pix.POOL,PIXART),(flux,"FLUX.1-dev",dev.POOLED,DEV)):
        if study and "confirmation" in study:
            q=study["confirmation"]
            score=q["scores"][role]["fid"] if model=="PixArt" else q["scores"][role]
            seconds=(q["timing"]["seconds"] if model=="PixArt" else q["median_seconds"])[role]
            status=" Both the measured feature bank and timing session were inherited." if not q["novel_point"] else ""
            aliases=", ".join(NAMES[protocol][a] for a in q["aliases"])
            out += [f"On the separate ordinary {model} panel, the pooled selection scored FID{q['n']} {score:.4f} "
                    f"at {seconds:.4f} s/image with {q['new_images']} new confirmation images.{status}"
                    +(f" The same checkpoint served as {aliases}." if aliases else ""),""]
    return out
