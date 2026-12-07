"""Validate the best observed physical FID40 endpoint by fixed-order FID100 and ordinary FID400."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import fcntl
from pathlib import Path

import numpy as np

import pixart_gain_finite_difference as fd
import pixart_local_secant_evaluate as ev
import pixart_trajectory_gain as parent
import pixart_kv_fid_search as grid
from pixart_last_step_fit import read
from pixart_last_step_paired2000 import objhash, groups, paired_estimates
from pixart_terminal_gradient import digest, record
from pixart_trajectory_panel import load
from search_fid_features import fid_terms

OUT=parent.OUT.parent/"trajectory_poll_winner_v1"
CENTER=parent.CENTER
POLL="poll"
EXTRAPOLATED="finite_difference"
OPTIONS=(CENTER,*fd.PROBES)
ROLES=(POLL,CENTER,EXTRAPOLATED)


def register(spec):
    peer=fd.OUT/"fit/completion.json"
    path=OUT/"protocol.json"
    plan=dict(center=spec["center"],fit_n=40,real_fit_n=2500,probe_h=fd.H,panels=spec["panels"],scorer=spec["scorer"],
        real_fit_panel=spec["real2500"],peer_fit=digest(peer),peer_protocol=digest(fd.OUT/"protocol.json"),
        peer_implementation=digest(fd.OUT/"implementation.json"),original_protocol=digest(parent.OUT/"protocol.json"),
        candidate_order=list(OPTIONS),
        timing_of_design="Designed after inspecting all four physical endpoint FID40 values and the center. "
            "Prospective for FID100 search and independent ordinary FID400 outcomes.",
        fit="Consider only the four already-rendered axial endpoints and the center. Accept a unique lowest "
            "FID40; any tie for the minimum retains center. Zero new training images, reverse sweeps and GPU calls.",
        search="One frozen winner against center on the common 100 fixed-reduction rows. Choose the physical winner "
            "only on strict FID100 improvement. Report the extrapolated physical-FD winner as an ineligible comparator.",
        confirm="Evaluate the policy output, center and extrapolated physical-FD winner on the common 400 ordinary "
            "rows against the identical reference. Share authenticated physical banks. Report each paired delete-group "
            "comparison. Reuse a verified same-round timing session covering the physical set if every quality bank "
            "is reused (prefer the physical-FD session over the parent session). Otherwise freshly interleave "
            "3 warmup and 10 measured calls for each distinct weight. Report actual timing source and number of new calls.")
    if path.exists():
        if read(path)["design"]!=plan:
            raise ValueError("Frozen observed-endpoint policy changed")
    else:
        if any((root/stage/"execution.json").exists() for root in (parent.OUT,fd.OUT,OUT) for stage in ("search","confirm")):
            raise ValueError("Register before held-out search or confirmation starts")
        record(path,dict(registered_utc=datetime.now(timezone.utc).isoformat(),design=plan),immutable=True)
    return digest(path)


def policy_winner(scores):
    if set(scores)!=set(OPTIONS) or not np.isfinite([scores[a] for a in OPTIONS]).all():
        raise ValueError("Expected five finite FID40 values")
    best=min(scores.values())
    tied=[a for a in OPTIONS if scores[a]==best]
    return tied[0] if len(tied)==1 else CENTER


def query_winner(scores):
    x,y=scores[POLL]["fid"],scores[CENTER]["fid"]
    if not np.isfinite([x,y]).all():
        raise ValueError("Invalid FID100")
    return POLL if x<y else CENTER


def fit(spec,rows,protocol):
    import plot_fid_latency as plot
    from plot_pixart_secant import gradient_evidence
    _,evidence=gradient_evidence(plot,spec,rows,digest(fd.OUT/"implementation.json"))
    actual=read(fd.OUT/"fit/completion.json")
    points={parent.BASE:[0.,0.],CENTER:spec["center"],**fd.probes(spec["center"])}
    _,_,physical=parent.packed_weights(points)
    if actual["physical"]!=physical or evidence["fit_sha256"]!=read(OUT/"protocol.json")["design"]["peer_fit"]:
        raise ValueError("Physical FID40 probe checkpoint differs from its registered score")
    scores={CENTER:evidence["center_fid"],**evidence["endpoint_fids"]}
    selected=policy_winner(scores)
    receipt=dict(protocol=protocol,n=len(rows),real_n=2500,manifest=spec["panels"]["fit"]["manifest"],
        fit_status="post-FID40 observed-endpoint policy",peer_fit=evidence["fit_sha256"],points=points,physical=physical,
        scores=scores,winner=selected,gains=points[selected],winner_physical=physical[selected],
        center_reference_features=actual["real_features"],center_feature_archive=evidence["center_archive"],
        endpoint_feature_archives=evidence["endpoint_archives"],new_images=0,new_reverse_sweeps=0)
    record(OUT/"fit.json",receipt,immutable=True)


def bind(protocol):
    paths=[Path(__file__),Path(fd.__file__),Path(parent.__file__),Path(grid.__file__),Path(ev.__file__),
           Path(__file__).with_name("plot_pixart_secant.py"),Path(__file__).with_name("pixart_trajectory_panel.py"),
           parent.ROOT/"scripts/search_fid_features.py"]
    path=OUT/"implementation.json"
    record(path,dict(protocol=protocol,sources={str(p.resolve().relative_to(parent.ROOT)):digest(p) for p in paths}),
           immutable=True)
    return digest(path)


def borrowed_clock(source,rows,physical):
    """Return actual same-session latency only when that session covered every required checkpoint."""
    is_fd=source==fd.OUT
    root=source/"confirm"
    done=root/"completion.json"
    result,ex=read(done),read(root/"execution.json")
    run=digest(root/"execution.json")
    if is_fd:
        clock_digest=result["latency"]
        keys=["secant",CENTER,"full"]
        representative={}
        roles={k:representative.setdefault(result["physical"][k],k) for k in keys}
        arms=list(representative.values())
    else:
        clock_digest=result["latency"]
        roles=result["roles"]
        arms=list(dict.fromkeys(roles.values()))
        representative={ex["physical"][a]:a for a in arms if a!=grid.MIXED}
    clock=root/"latency.json"
    receipt=read(clock)
    expected_selection=digest(source/"search/selection.json")
    if (result["run"]!=run or result["selection"]!=expected_selection or result["status"]!="measured"
            or result["n"]!=len(rows) or clock_digest!=digest(clock)):
        raise ValueError("Peer timing source changed")
    grid.validate_timing(receipt,arms,rows,run,grid.timing_order(rows,arms))
    expected=({k:receipt["median_seconds"][a] for k,a in roles.items()} if is_fd else receipt["median_seconds"])
    if result["seconds"]!=expected:
        raise ValueError("Peer published times differ from the measured ordinary session")
    if not set(physical.values())<=set(representative):
        return None
    timed={k:representative[h] for k,h in physical.items()}
    return dict(scope="reused physical FD session" if is_fd else "reused full STE session",session=run,
                path=str(clock.relative_to(parent.ROOT)),sha256=digest(clock),arm=timed,
                seconds={k:receipt["median_seconds"][a] for k,a in timed.items()},new_warmup_calls=0,new_timed_calls=0)


def store_result(path,receipt):
    if not path.exists():
        record(path,receipt,immutable=True)
        return
    # BLAS reductions on regenerated scores/contrasts may vary in the final floating point digits.
    def same(a,b):
        if isinstance(a,dict) and isinstance(b,dict):
            return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
        if isinstance(a,list) and isinstance(b,list):
            return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b,strict=True))
        if isinstance(a,float) and isinstance(b,float):
            return abs(a-b)<=1e-7
        return a==b
    if not same(receipt,read(path)):
        raise ValueError("Published endpoint-policy measurements disagree with verified source banks")


def evaluate(stage,spec,rows,impl):
    selected_fit=OUT/"fit.json"
    frozen=read(selected_fit)
    measured=read(fd.OUT/"fit/completion.json")
    expected_scores={CENTER:measured["center_fid"],**measured["endpoint_fids"]}
    picked=policy_winner(expected_scores)
    if (frozen["scores"]!=expected_scores or frozen["physical"]!=measured["physical"] or
            frozen["protocol"]!=digest(OUT/"protocol.json") or frozen["peer_fit"]!=digest(fd.OUT/"fit/completion.json")
            or frozen["winner"]!=picked or frozen["gains"]!=frozen["points"][picked]
            or frozen["winner_physical"]!=frozen["physical"][picked]):
        raise ValueError("Observed-endpoint fit changed")
    selection=OUT/"search/selection.json"
    folder=OUT/stage
    done=selection if stage=="search" else folder/"completion.json"
    chosen_gains=frozen["gains"]
    search_sha=None
    if stage=="confirm":
        search=read(selection)
        choice=query_winner(search["scores"])
        if (search["fit"]!=digest(selected_fit) or search["impl"]!=impl or search["winner"]!=choice or
                search["gains"]!=search["points"][choice] or search["physical"][POLL]!=frozen["winner_physical"]):
            raise ValueError("Observed-endpoint FID100 policy changed")
        chosen_gains=search["gains"]
        search_sha=digest(selection)
    # Shared stages already generated these rows. Hash their cached embeddings without invoking an encoder.
    cache=parent.ROOT/"artifacts/embeddings/pixart"
    embeddings=objhash([digest(cache/(parent.encoder_cache_key(r)+".pt")) for r in rows])
    catalog,reference,refhash,controls,peers=ev.peer_banks(stage,spec,rows,embeddings)
    points={parent.BASE:[0.,0.],CENTER:spec["center"],POLL:chosen_gains,EXTRAPOLATED:controls[EXTRAPOLATED]}
    weights,alias,all_hashes=parent.packed_weights(points)
    physical={a:all_hashes[a] for a in ROLES}
    expected=frozen["winner_physical"] if stage=="search" else search["physical"][choice]
    if physical[POLL]!=expected:
        raise ValueError("Frozen endpoint-policy weights do not match the actually packed candidate")
    _,needed=fd.routing(ROLES,physical,catalog)
    if any(a!=POLL for a in needed):
        raise ValueError("Center or extrapolated FD reference missing from peer banks")
    common=dict(impl=impl,fit=digest(selected_fit),manifest=spec["panels"][stage]["manifest"],
        peers=peers,selection=search_sha,stage=stage,points=points,physical=physical,
        reference_sha256=refhash,reduction="fixed" if stage=="search" else "ordinary")
    ex=folder/"execution.json"
    record(ex,dict(**common,embeddings=embeddings,generated=needed),immutable=True)
    run=digest(ex)
    timing=None
    if stage=="confirm" and not needed:
        for source in (fd.OUT,parent.OUT):
            timing=borrowed_clock(source,rows,physical)
            if timing is not None:
                break
    needs_deployment=bool(needed or (stage=="confirm" and timing is None))
    deploy=None
    if needs_deployment and not done.exists():
        parent.runtime()
        deploy=grid.Deployment({parent.BASE:weights[parent.BASE],**{a:weights[alias[a]] for a in ROLES}},mixed=False)
    if needed:
        ctx=parent.FixedPixArtDown(deploy.native.transformer).enabled() if stage=="search" and deploy is not None else nullcontext()
        with ctx:
            fresh,summary=grid.measure(folder,rows,needed,run,spec["scorer"],deploy)
        for a in needed:
            catalog[physical[a]]=(fresh[a],folder,a,summary["feature_sha256"][a])
    banks={a:catalog[physical[a]][0] for a in ROLES}
    scores={a:fid_terms(mat,reference) for a,mat in banks.items()}
    sources={}
    for a in ROLES:
        _,origin,arm,h=catalog[physical[a]]
        sources[a]=dict(physical=physical[a],features=str((origin/"features"/(arm+".npz")).relative_to(parent.ROOT)),
                        feature_sha256=h)
    receipt=dict(**common,status="measured",run=run,n=len(rows),scores=scores,sources=sources,new_images=len(needed)*len(rows))
    if stage=="search":
        winner=query_winner(scores)
        receipt.update(winner=winner,gains=points[winner],selected_physical=physical[winner],
            fid100_minus_center=scores[winner]["fid"]-scores[CENTER]["fid"],
            fid100_minus_extrapolated_fd=scores[winner]["fid"]-scores[EXTRAPOLATED]["fid"])
    else:
        if timing is None:
            representatives={}
            aliases={a:representatives.setdefault(h,a) for a,h in physical.items()}
            arms=list(representatives.values())
            clock=folder/"latency.json"
            if done.exists() and not clock.is_file():
                raise ValueError("Published endpoint-policy timing missing")
            times=grid.benchmark(folder,deploy,rows,arms,run)
            timing=dict(scope="new endpoint-policy session",session=run,path=str(clock.relative_to(parent.ROOT)),
                sha256=digest(clock),arm=aliases,seconds={a:times[b] for a,b in aliases.items()},
                new_warmup_calls=3*len(arms),new_timed_calls=10*len(arms))
        groups_for_rows=groups(rows)
        receipt.update(selected_physical=physical[POLL],timing=timing,
            contrasts={a:paired_estimates(banks[POLL],banks[a],reference,groups_for_rows) for a in (CENTER,EXTRAPOLATED)})
    store_result(done,receipt)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fit","search","confirm"))
    stage=parser.parse_args().stage
    spec,panels=load()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/".lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol=register(spec)
        impl=bind(protocol)
        if stage=="fit":
            fit(spec,panels["fit"],protocol)
            return
        if stage=="confirm" and not (OUT/"search/selection.json").is_file():
            raise ValueError("Freeze FID100 selection before ordinary confirmation")
        evaluate("search",spec,panels["search"],impl)
        if stage=="confirm":
            evaluate("confirm",spec,panels["confirm"],impl)


if __name__=="__main__":
    main()
