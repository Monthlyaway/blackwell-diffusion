"""Audit the observed FID40 endpoint and its prospective scalar FID100/FID400 decisions."""
import pixart_poll_winner as poll
from plot_pixart_gated400 import contrast
from plot_pixart_local_secant import verify_bound
from plot_pixart_secant import gradient_evidence

PANEL="pixart_poll400"
TITLE="PixArt-Σ · accept the lowest measured FID40 endpoint"
NAMES={poll.POLL:"Observed endpoint",poll.CENTER:"Grid center",poll.EXTRAPOLATED:"FID secant"}
STYLES={poll.POLL:"terminal",poll.CENTER:"gain",poll.EXTRAPOLATED:"stable"}


def accepted_fit(plot,spec,rows):
    root=poll.OUT
    protocol=root/"protocol.json"
    impl=root/"implementation.json"
    verify_bound(plot,impl,protocol)
    design=plot.read(protocol)["design"]
    fit=plot.read(root/"fit.json")
    actual=plot.read(poll.fd.OUT/"fit/completion.json")
    _,source=gradient_evidence(plot,spec,rows,plot.digest(poll.fd.OUT/"implementation.json"))
    scores={poll.CENTER:source["center_fid"],**source["endpoint_fids"]}
    points={poll.parent.BASE:[0.,0.],poll.CENTER:spec["center"],**poll.fd.probes(spec["center"])}
    winner=poll.policy_winner(scores)
    plot.require(fit["protocol"]==plot.digest(protocol) and fit["peer_fit"]==design["peer_fit"]==source["fit_sha256"] and
                 design["original_protocol"]==plot.digest(poll.parent.OUT/"protocol.json") and
                 design["peer_protocol"]==plot.digest(poll.fd.OUT/"protocol.json") and
                 design["peer_implementation"]==plot.digest(poll.fd.OUT/"implementation.json") and
                 design["panels"]==spec["panels"] and design["scorer"]==spec["scorer"] and
                 design["real_fit_panel"]==spec["real2500"] and design["center"]==spec["center"] and
                 design["candidate_order"]==list(poll.OPTIONS) and design["probe_h"]==poll.fd.H and
                 fit["real_n"]==design["real_fit_n"]==2500 and fit["n"]==design["fit_n"]==len(rows)==40 and
                 fit["manifest"]==spec["panels"]["fit"]["manifest"] and fit["scores"]==scores and fit["points"]==points and
                 fit["physical"]==actual["physical"] and fit["winner"]==winner and fit["gains"]==points[winner] and
                 fit["winner_physical"]==actual["physical"][winner] and fit["center_reference_features"]==actual["real_features"] and
                 fit["center_feature_archive"]==source["center_archive"] and fit["endpoint_feature_archives"]==source["endpoint_archives"] and
                 fit["new_images"]==fit["new_reverse_sweeps"]==0,"Observed-endpoint training scores or physical choice changed")
    return dict(n=fit["n"],real_n=fit["real_n"],scores=scores,winner=winner,gains=fit["gains"],physical=fit["winner_physical"],
                archive_sha256={poll.CENTER:source["center_archive"],**source["endpoint_archives"]},new_images=0,
                source=plot.rel(root/"fit.json"),sha256=plot.digest(root/"fit.json"),registration_sha256=plot.digest(protocol),
                scope=design["timing_of_design"])


def stage_banks(plot,stage,spec,rows,gains,physical,selection):
    root=poll.OUT
    folder=root/stage
    path=folder/("selection.json" if stage=="search" else "completion.json")
    ex=folder/"execution.json"
    run=plot.digest(ex)
    result,execution=plot.read(path),plot.read(ex)
    # The peer verifies the PNG -> feature and reference image receipts for the exact row order.
    cache=poll.parent.ROOT/"artifacts/embeddings/pixart"
    embeddings=poll.objhash([plot.digest(cache/(poll.parent.encoder_cache_key(r)+".pt")) for r in rows])
    catalog,reference,refhash,controls,peer_hashes=poll.ev.peer_banks(stage,spec,rows,embeddings)
    points={poll.parent.BASE:[0.,0.],poll.CENTER:spec["center"],poll.POLL:gains,poll.EXTRAPOLATED:controls[poll.EXTRAPOLATED]}
    _,_,packed=poll.parent.packed_weights(points)
    hashes={a:packed[a] for a in poll.ROLES}
    _,needed=poll.fd.routing(poll.ROLES,hashes,catalog)
    common=dict(impl=plot.digest(root/"implementation.json"),fit=plot.digest(root/"fit.json"),manifest=spec["panels"][stage]["manifest"],
                peers=peer_hashes,selection=selection,stage=stage,points=points,physical=hashes,reference_sha256=refhash,
                reduction="fixed" if stage=="search" else "ordinary")
    plot.require(result["run"]==run and execution["embeddings"]==embeddings and all(result[k]==execution[k]==v for k,v in common.items())
                 and hashes[poll.POLL]==physical and execution["generated"]==needed and set(needed)<={poll.POLL}
                 and result["n"]==len(rows) and result["status"]=="measured"
                 and result["new_images"]==len(rows)*len(needed) and set(result["scores"])==set(result["sources"])==set(poll.ROLES),
                 "Invalid observed-endpoint physical measurement route")
    if needed:
        fresh,sources=poll.grid.measure(folder,rows,needed,run,spec["scorer"],deployment=None)
        for a in needed:
            catalog[hashes[a]]=(fresh[a],folder,a,sources["feature_sha256"][a])
    banks={}
    for a in poll.ROLES:
        feat,origin,arm,h=catalog[hashes[a]]
        src=dict(physical=hashes[a],features=plot.rel(origin/"features"/(arm+".npz")),feature_sha256=h)
        terms=plot.fid_terms(feat,reference)
        plot.require(result["sources"][a]==src and result["scores"][a].keys()==terms.keys() and
                     all(abs(v-result["scores"][a][k])<1e-7 for k,v in terms.items()),
                     "Observed-endpoint score differs from its same-panel feature archive")
        banks[a]=(h,feat)
    return result,banks,(refhash,reference)


def clock_source(plot,end,rows):
    expected=None
    if not end["new_images"]:
        for root in (poll.fd.OUT,poll.parent.OUT):
            expected=poll.borrowed_clock(root,rows,end["physical"])
            if expected is not None:
                break
    if expected is None:
        clock=poll.OUT/"confirm/latency.json"
        raw=plot.read(clock)
        representatives={}
        roles={a:representatives.setdefault(end["physical"][a],a) for a in poll.ROLES}
        arms=list(representatives.values())
        poll.grid.validate_timing(raw,arms,rows,end["run"],poll.grid.timing_order(rows,arms))
        expected=dict(scope="new endpoint-policy session",session=end["run"],path=plot.rel(clock),sha256=plot.digest(clock),
                      arm=roles,seconds={a:raw["median_seconds"][r] for a,r in roles.items()},
                      new_warmup_calls=len(arms)*3,new_timed_calls=len(arms)*10)
    plot.require(end["timing"]==expected,"Ordinary endpoint latency source, sample count or scope changed")
    return expected,plot.read(poll.parent.ROOT/expected["path"])


def collect(plot,metrics,points,intervals,pending):
    root=poll.OUT
    fit,sel,done=root/"fit.json",root/"search/selection.json",root/"confirm/completion.json"
    def waiting(path):
        pending.append(dict(model="pixart",study=root.name,missing=[plot.rel(path)]))
    if not fit.exists():
        plot.require(not sel.exists() and not done.exists(),"Missing retrospective endpoint fit")
        waiting(fit)
        return None
    spec,panels=poll.load()
    frozen=accepted_fit(plot,spec,panels["fit"])
    audit=dict(fit=frozen)
    if not sel.exists():
        plot.require(not done.exists(),"Missing prospective endpoint selection")
        waiting(sel)
        return audit
    search,_,_=stage_banks(plot,"search",spec,panels["search"],frozen["gains"],frozen["physical"],None)
    winner=poll.query_winner(search["scores"])
    score={a:t["fid"] for a,t in search["scores"].items()}
    plot.require(search["winner"]==winner and search["gains"]==search["points"][winner] and
                 search["selected_physical"]==search["physical"][winner] and
                 abs(search["fid100_minus_center"]-(score[winner]-score[poll.CENTER]))<1e-7 and
                 abs(search["fid100_minus_extrapolated_fd"]-(score[winner]-score[poll.EXTRAPOLATED]))<1e-7,
                 "Observed-endpoint FID100 acceptance changed")
    audit["search"]=dict(n=search["n"],winner=winner,gains=search["gains"],fid=score,physical=search["physical"],
                         new_images=search["new_images"],reference_sha256=search["reference_sha256"],sources=search["sources"],
                         source=plot.rel(sel),sha256=plot.digest(sel))
    if not done.exists():
        waiting(done)
        return audit
    rows=panels["confirm"]
    end,banks,reference=stage_banks(plot,"confirm",spec,rows,search["gains"],search["selected_physical"],plot.digest(sel))
    timing,raw_clock=clock_source(plot,end,rows)
    physical=end["physical"]
    ctrl=[poll.CENTER,poll.EXTRAPOLATED]
    plot.require(end["selected_physical"]==physical[poll.POLL] and set(end["contrasts"])==set(ctrl),
                 "Independent endpoint comparison roles changed")
    by_hash={}
    roles={a:by_hash.setdefault(physical[a],a) for a in poll.ROLES}
    novel=(physical[poll.POLL] not in {physical[a] for a in ctrl} and
           bool(end["new_images"] or timing["new_timed_calls"]))
    if novel:
        for a in by_hash.values():
            same=[k for k,v in roles.items() if v==a]
            src=end["sources"][a]
            t=timing["arm"][a]
            sample=dict(samples=raw_clock["samples"][t],median_seconds=raw_clock["median_seconds"][t])
            label=NAMES[a] if len(same)==1 else "Center = FID secant"
            data=dict(trajectory="ordinary",gains=end["points"][a],packed_sha256=physical[a],
                      feature_source=src["features"],timing_session=timing["session"],timing_scope=timing["scope"],
                      native_projections=280,total_projections=280)
            arm=plot.Arm(poll.parent.ROOT/src["features"],banks[a][0],end["scores"][a]["fid"],sample,data,same,a,label,STYLES[a])
            entry=plot.development_row("pixart",PANEL,arm,len(rows),[r["id"] for r in rows],spec["panels"]["confirm"]["manifest"],
                                       20,done,poll.parent.ROOT/timing["path"],sel)
            points.append(dict(entry,native_projection_count=280,total_projection_count=280))
    pairs={}
    for a in ctrl:
        row=contrast(plot,metrics,PANEL,"poll_minus_"+a,roles[poll.POLL],roles[a],banks[poll.POLL],banks[a],
                     reference,poll.groups(rows),end["contrasts"][a],done,False)
        row.update(speedup_vs_control=timing["seconds"][a]/timing["seconds"][poll.POLL])
        pairs[a]=row
        if novel:
            intervals.append(row)
    audit["confirmation"]=dict(n=end["n"],winner=winner,novel_plot_point=novel,fid={a:t["fid"] for a,t in end["scores"].items()},
        physical=physical,timing=timing,sources=end["sources"],new_images=end["new_images"],
        reference_sha256=end["reference_sha256"],contrasts=pairs,source=plot.rel(done),sha256=plot.digest(done))
    return audit


def notes(audit):
    if not audit:
        return []
    f=audit["fit"]
    text=(f"The endpoint policy was chosen after inspecting the five FID40 scores. Its observed winner had "
          f"K/V gains {f['gains']} and FID40 {f['scores'][f['winner']]:.4f}, against {f['scores'][poll.CENTER]:.4f} "
          f"at the center. It reused all fit images. The FID100 acceptance rule and ordinary FID400 comparison were "
          f"registered before their first measurements.")
    if "search" in audit:
        s=audit["search"]
        decision="the measured endpoint" if s["winner"]==poll.POLL else "the center"
        text+=(f" FID100 was {s['fid'][poll.POLL]:.4f} for the endpoint, {s['fid'][poll.CENTER]:.4f} for the center, "
               f"and {s['fid'][poll.EXTRAPOLATED]:.4f} for the extrapolated finite-difference choice. The policy selected {decision}.")
    if "confirmation" in audit:
        q=audit["confirmation"]
        aliases=[NAMES[a] for a in (poll.CENTER,poll.EXTRAPOLATED) if q["physical"][a]==q["physical"][poll.POLL]]
        t=q["timing"]
        text+=(f" Ordinary FID400 was {q['fid'][poll.POLL]:.4f} for the selection, {q['fid'][poll.CENTER]:.4f} for "
               f"the center and {q['fid'][poll.EXTRAPOLATED]:.4f} for the extrapolated choice. "
               f"The selected model took {t['seconds'][poll.POLL]:.3f} s/image ({t['scope']}). This comparison generated "
               f"{q['new_images']} new quality images and {t['new_timed_calls']} new timed calls.")
        if aliases:
            text+=" The selected physical checkpoint is identical to "+" and ".join(aliases)+"."
        for a in (poll.CENTER,poll.EXTRAPOLATED):
            pair=q["contrasts"][a]
            lo,hi=pair["approximate_t95"]
            text+=f" Compared with {NAMES[a]}, ΔFID400 was {pair['difference']:+.4f} [{lo:+.4f}, {hi:+.4f}]."
    return [text,""]
