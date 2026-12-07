"""Account for realized FID40 training work and completed search/deployment stages on the single GPU."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"scripts"))
from atomic_metadata import atomic_write_text

PIX=ROOT/"results/pixart"
PARENT=PIX/"trajectory_gain_fid_v1"
FD=PIX/"trajectory_gain_finite_difference_v1"
LOCAL=PIX/"trajectory_local_kv_secant_v1"
OUT=PIX/"trajectory_fit_cost_v1"
FOLDERS={"full_ste":PARENT,"physical_fd":FD,"local_secant":LOCAL}
LABELS={"full_ste":"pixart-trajectory-gain-fit","physical_fd":"pixart-trajectory-secant-fit",
        "local_secant":"pixart-local-output-fid-fit"}
NAMES={"full_ste":"Full STE + terminal readout","physical_fd":"Physical FID finite differences",
       "local_secant":"Local K/V output secants"}
DEFAULT_LOG=ROOT/"artifacts/logs/direct_research.log"


def read(path):
    return json.loads(path.read_text())


def markers():
    return {k:v/("fit.json" if k=="local_secant" else "fit/completion.json") for k,v in FOLDERS.items()}


def check(ok,message):
    if not ok:
        raise ValueError(message)


def cost_label(label):
    # Preserve the literal stage name in every event while accounting for the repaired replay as the same method.
    return "pixart-local-output-fid-fit" if label=="pixart-local-output-fid-fit-shared-backward" else label


def boundaries(paths, wanted):
    """Hash selected immutable event lines. Queue logs may grow, overlap or omit a killed attempt's end."""
    events={}
    for path in paths:
        for line in path.read_text().splitlines():
            parts=line.split()
            if len(parts)<2 or cost_label(parts[1]) not in wanted or parts[0] not in {"START","INCOMPLETE","COMPLETE"}:
                continue
            check(len(parts)==3,"Malformed queue boundary: "+line)
            key=(parts[1],parts[2],parts[0])
            ts=datetime.fromisoformat(parts[2].replace(",","."))
            check(ts.tzinfo is not None,"Queue timestamp lacks timezone")
            event=events.setdefault(key,dict(kind=parts[0],stamp=parts[2],label=parts[1],
                line_sha256=sha256(line.encode()).hexdigest(),logs=[]))
            name=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
            if name not in event["logs"]:
                event["logs"].append(name)
    def stamp(event):
        return datetime.fromisoformat(event["stamp"].replace(",","."))
    ledger={}
    for label in wanted:
        attempts=[]
        current=None
        for event in sorted((v for v in events.values() if cost_label(v["label"])==label),key=stamp):
            if event["kind"]=="START":
                if current:
                    attempts.append(dict(start=current,end=None,seconds=None))
                current=event
                continue
            seconds=(stamp(event)-stamp(current)).total_seconds() if current else None
            attempts.append(dict(start=current,end=event,seconds=seconds))
            current=None
        if current:
            attempts.append(dict(start=current,end=None,seconds=None))
        closed=sum(a["seconds"] for a in attempts if a["seconds"] is not None)
        complete=bool(attempts and attempts[-1]["end"] and attempts[-1]["end"]["kind"]=="COMPLETE"
                      and all(a["seconds"] is not None for a in attempts))
        ledger[label]=dict(attempts=attempts,bounded_seconds=closed if attempts else None,
                           total_queue_seconds=closed if complete else None)
    return ledger


def useful_work(n, reverse_steps, endpoint_images, reused_center, extra_local_calls, reused_image_vjps, archived_seeds):
    """Completed physical outputs count once. They describe useful work; logs charge retries separately."""
    check(len(reverse_steps)==2 and all(len(a)==n and all(s==20 for s in a) for a in reverse_steps),
          "Two full, 20-step adjoints per center prompt are required across the two trajectory trainers")
    check(reused_center and endpoint_images==4*n and extra_local_calls==2*56*n and
          0<=reused_image_vjps<=archived_seeds<=n,"Incompatible endpoint or shared-center accounting")
    return {
        "full_ste":dict(fresh_full_generations=n,shared_center_pngs_read=0,full_reverse_sweeps=n,
                        denoiser_reverse_steps=sum(reverse_steps[0]),local_endpoint_projections=0,
                        fresh_image_side_vjp_evaluations=n,archived_image_side_vjps_written=archived_seeds,
                        reused_image_side_vjps=0,terminal_extra_reverse_sweeps=0),
        "physical_fd":dict(fresh_full_generations=endpoint_images,shared_center_pngs_read=n,
                           full_reverse_sweeps=0,denoiser_reverse_steps=0,local_endpoint_projections=0,
                           fresh_image_side_vjp_evaluations=0,reused_image_side_vjps=0),
        "local_secant":dict(fresh_full_generations=0,shared_center_pngs_read=n,full_reverse_sweeps=n,
                            denoiser_reverse_steps=sum(reverse_steps[1]),local_endpoint_projections=extra_local_calls,
                            fresh_image_side_vjp_evaluations=n-reused_image_vjps,reused_image_side_vjps=reused_image_vjps)}


def count_steps(entry):
    steps=entry["steps"]
    check([s["step"] for s in steps]==list(range(len(steps))) and len(entry["per_step_gains"])==len(steps),
          "Reverse trace does not contain every distinct denoising step")
    return len(steps)


def fit_ledger(paths):
    import plot_fid_latency as plot
    import plot_pixart_local_secant as local_plot
    import plot_pixart_secant as fd_plot
    import pixart_secant_trajectory as latents
    from pixart_trajectory_panel import load
    from pixart_last_step_paired2000 import objhash

    spec,panels=load()
    rows=panels["fit"]
    # Both readers replay source verification on CPU, including the training FID, PNGs, weights
    # and cotangent hashes. Their measurements carry no new accelerator work.
    local=local_plot.direction(plot,rows,spec)
    _,fd=fd_plot.gradient_evidence(plot,spec,rows,plot.digest(FD/"implementation.json"))
    files=markers()
    parent,physical,loc=[read(p) for p in files.values()]
    check(local["n"]==len(rows)==parent["n"]==40 and local["physical"]==fd["components"]["fid_secant"],
          "The three fits have different training centers or panels")
    origin=PARENT/"fit"
    original_steps=[]
    local_steps=[]
    projections=[]
    seeds=[]
    used=0
    traces=[]
    observed_layer_files=[]
    for r in rows:
        stem=r["filename"]
        rec=read(origin/"rows"/(stem+".json"))
        old=read(origin/"gradients"/(stem+".json"))
        new=read(LOCAL/"gradients"/(stem+".json"))
        trace=plot.digest(origin/"captures"/(stem+".pt"))
        png=plot.digest(origin/"images"/(stem+".png"))
        check(rec["id"]==r["id"] and rec["seed"]==r["seed"] and
              rec["trace"]==old["trace"]==trace and rec["png"]==old["png"]==png,
              "Center trace or image does not match the fitted adjoint")
        traces.append(trace)
        original_steps.append(count_steps(old["trajectory_audit"]))
        local_steps.append(count_steps(new["trajectory"]))
        check(type(new["reused_image_vjp"]) is bool and new["local"]["physical_endpoint_calls"]==112,
              "Per-row shared cotangent or physical projection accounting changed")
        archive=LOCAL/"image_cotangents"/(stem+".pt")
        if archive.exists():
            seeds.append(plot.digest(archive))
        check(not new["reused_image_vjp"] or archive.is_file(),"Missing reused center cotangent archive")
        layer=PIX/"trajectory_gain_layer_contributions_v1/original"/(stem+".json")
        if layer.exists():
            monitor=read(layer)
            check(monitor["source"]==rec and archive.exists() and monitor["image_archive"]==plot.digest(archive),
                  "Passive layer observer does not refer to its center trace and image VJP")
            observed_layer_files.append(plot.digest(layer))
        used+=new["reused_image_vjp"]
        projections.append(new["local"]["physical_endpoint_calls"])
    capture=latents.OUT/"capture.json"
    ex=read(FD/"fit/execution.json")
    cap=read(capture)
    design=read(latents.OUT/"design.json")["design"]
    check(cap["design_sha256"]==plot.digest(latents.OUT/"design.json") and cap["n"]==len(rows) and cap["run"]==physical["run"] and
          physical["trajectory_capture_sha256"]==plot.digest(capture) and cap["arms"]==ex["arms"] and
          cap["capture_sha256"]==latents.checked_ids(rows,FD/"fit",cap["run"],
              ex["arms"],ex["physical"],{**design["physical_points"],"grid_center":spec["center"]},complete=True)
          and set(ex["arms"])==set(fd_plot.fd.PROBES),"Passive physical trajectory archives differ from realized endpoint images")
    work=useful_work(len(rows),(original_steps,local_steps),fd["probe_images"],fd["reused_center_images"],
                    sum(projections),used,len(seeds))
    check(sum(projections)==loc["local_projections"] and used==loc["reused_image_vjps"] and
          loc["new_full_generations"]==0,"Local completion counters disagree with per-row work")
    stage=boundaries(paths,[*LABELS.values(),"pixart-trajectory-gain-pilot","pixart-trajectory-secant-comparison"])
    for name,counts in work.items():
        counts.update(completion=plot.rel(files[name]),completion_sha256=plot.digest(files[name]),queue=stage[LABELS[name]])
    return dict(
        code_sha256=plot.digest(Path(__file__)), manifest_sha256=spec["panels"]["fit"]["manifest"],generation=dict(n=len(rows),steps=20,resolution=1024,
        reference_n=2500),methods=work,local_gate=local["advance"],gradient_cosines={k:local[k] for k in
        ("local_vs_physical","original_vs_physical")},trial_fid=local["fid"],
        shared=dict(producer="full_ste",features_sha256=parent["features"],reference_features_sha256=local["real_features"],
                    feature_cotangents_sha256=local["cotangents"],center_feature_archive_sha256=fd["center_archive"],
                    center_trace_files=len(traces),center_trace_hash=objhash(traces),image_cotangent_archives=len(seeds),
                    image_cotangent_archives_sha256=objhash(seeds),local_reused_image_vjps=used,
                    passive_layer_records=len(observed_layer_files),passive_layer_records_sha256=objhash(observed_layer_files)),
        physical_probes=dict(endpoint_feature_archives=fd["endpoint_archives"],trajectory_arrays=cap["n"]*len(cap["arms"]),
                             ordered_trajectory_sha256=cap["capture_sha256"],capture_receipt_sha256=plot.digest(capture)),
        separate_prerequisite_queue={k:stage[k] for k in ("pixart-trajectory-gain-pilot","pixart-trajectory-secant-comparison")},
        scope="Queue stage START through COMPLETE, including model construction, source verification, scoring, passive observers "
              "and intermediate writes; bounded failed attempts are charged. The later plot, other scheduled jobs and gaps "
              "between attempts are excluded. Truncated/missing timing is null. Counts describe completed unique outputs and "
              "audited reverse sweeps; discarded work on a retry may only be visible in queue time.",
        shared_cost="The full STE stage produced the center images, feature bank, traces and image-side cotangent archives. "
                    "The physical FD stage used the endpoint FIDs for its update and recomputed the center feature cotangent "
                    "for its slope diagnostic. The local secant stage consumed the center traces and used archived "
                    "image-side VJPs where available. Its fit gate also used the physical-FD comparison. These queue times "
                    "measure incremental costs in this shared execution order.")


def downstream(fit):
    """Read optional stage receipts separately from the frozen fit-only queue clock."""
    import plot_fid_latency as plot
    import pixart_kv_fid_search as grid
    from pixart_trajectory_panel import load
    spec,panels=load()
    output={}
    for key,folder in FOLDERS.items():
        info=output[key]={}
        src=markers()[key]
        search=folder/"search/selection.json"
        done=folder/"confirm/completion.json"
        if search.is_file():
            sel=read(search)
            check(sel["fit"]==plot.digest(src),"Changed selected fit")
            if sel.get("status")=="fit_gate_closed":
                check(key=="local_secant" and not fit["local_gate"] and sel["n"]==sel["new_images"]==0,"Invalid closed search")
                info["search"]=dict(status="fit_gate_closed",n=0,fresh_full_generations=0,receipt=plot.rel(search),
                                    sha256=plot.digest(search))
            else:
                ex=folder/"search/execution.json"
                run=read(ex)
                check(sel["run"]==plot.digest(ex) and run["manifest"]==spec["panels"]["search"]["manifest"] and
                      sel["n"]==len(panels["search"])==100,"Mismatched timed search cohort")
                arms=list(dict.fromkeys(run["roles"].values())) if key=="full_ste" else run["generated"]
                uniq=[]
                if arms:
                    for row in panels["search"]:
                        receipt=folder/"search/rows"/(row["filename"]+".json")
                        entry=read(receipt)
                        check(entry["id"]==row["id"] and entry["seed"]==row["seed"] and entry["run"]==sel["run"] and
                              set(entry["images"])==set(arms),"Unexpected search receipt")
                        for a in arms:
                            img=folder/"search/images"/a/(row["filename"]+".png")
                            check(plot.digest(img)==entry["images"][a],"Changed search image")
                        uniq.append(plot.digest(receipt))
                count=len(arms)*len(uniq)
                check(sel.get("new_images",count)==count and (arms or key!="full_ste"),"Changed new image count")
                info["search"]=dict(status="measured",n=sel["n"],fresh_full_generations=count,
                    generated_arms=arms,receipt=plot.rel(search),sha256=plot.digest(search),
                    winners=sel.get("winners",sel.get("winner")),
                    scope="Stage-wide new images, including any controls and shared candidate arms.")
        if done.is_file():
            end=read(done)
            check(search.is_file() or (key=="local_secant" and end.get("status")=="fit_gate_closed"),"Missing search receipt")
            if end.get("n")==0:
                check(key=="local_secant" and end["fit"]==plot.digest(src) and
                      (end["status"]=="fit_gate_closed" and not fit["local_gate"] or
                       end["status"]=="center_won_search" and end["selection"]==plot.digest(search) and sel["winner"]=="grid_center"),
                      "Conflicting zero-image deployment receipt")
                info["deployment"]=dict(status=end["status"],n=0)
                continue
            labels=(end["roles"] if key=="full_ste" else None)
            if labels is None:
                order=(["secant","grid_center","full"] if key=="physical_fd" else
                       ["local","grid_center","full","finite_difference"])
                distinct={}
                labels={r:distinct.setdefault(end["physical"][r],r) for r in order}
            arms=list(dict.fromkeys(labels.values()))
            clock=folder/"confirm/latency.json"
            timing=read(clock)
            ex=folder/"confirm/execution.json"
            execinfo=read(ex)
            check(end["n"]==len(panels["confirm"])==400 and end["status"]=="measured" and end["selection"]==plot.digest(search)
                  and end["run"]==plot.digest(ex) and execinfo["manifest"]==spec["panels"]["confirm"]["manifest"] and
                  end.get("latency",end.get("latency_sha256"))==plot.digest(clock),"Different ordinary deployment run")
            grid.validate_timing(timing,arms,panels["confirm"],end["run"],grid.timing_order(panels["confirm"],arms))
            info["deployment"]=dict(n=end["n"],status="measured",median_seconds_per_image={a:timing["median_seconds"][b]
                    for a,b in labels.items()},latency_receipt=plot.rel(clock),latency_sha256=plot.digest(clock))
    return output


def markdown(ledger,extra):
    def number(v):
        return f"{v:.2f}" if v is not None else "unknown"
    lines=["# PixArt FID40 optimization cost","",
           "Training used 40 common prompts, 20 denoising steps and 2,500 real reference images. "
           "The terminal STE readout shares the full STE reverse pass.","",
           "| Trainer | Fit queue seconds | New full images | Reverse sweeps | Denoiser reverse steps | Local K/V endpoint calls | Reused image-side VJPs |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name,m in ledger["methods"].items():
        lines.append(f'| {NAMES[name]} | {number(m["queue"]["total_queue_seconds"])} | {m["fresh_full_generations"]} | '
                     f'{m["full_reverse_sweeps"]} | {m["denoiser_reverse_steps"]} | {m["local_endpoint_projections"]} | {m["reused_image_side_vjps"]} |')
    lines+=["",ledger["scope"],"",ledger["shared_cost"],"",
            f'Local FID40 direction gate: {"passed" if ledger["local_gate"] else "closed"}.',
            "","| Separate prerequisite | Queue seconds |","| --- | ---: |"]
    for k,v in ledger["separate_prerequisite_queue"].items():
        lines.append(f'| {k} | {number(v["total_queue_seconds"])} |')
    if any(extra.values()):
        lines+=["","| Trainer | FID100 stage | New search images | Ordinary deployment |",
                "| --- | --- | ---: | --- |"]
        for k,stages in extra.items():
            s,d=stages.get("search",{}),stages.get("deployment",{})
            val=(" · ".join(f'{a} {v:.3f} s/image' for a,v in d["median_seconds_per_image"].items())
                 if d.get("median_seconds_per_image") else d.get("status","pending"))
            lines.append(f'| {NAMES[k]} | {s.get("status","pending")} | {s.get("fresh_full_generations","—")} | {val} |')
    lines+=["","[Fit receipts and queue boundaries](fit.json)",""]
    return "\n".join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue-log",type=Path,action="append",help="Additional copy or segment of the single-card queue log")
    args=parser.parse_args()
    pending=[str(p.relative_to(ROOT)) for p in markers().values() if not p.is_file()]
    if pending:
        print("Pending fit receipts: "+", ".join(pending))
        return
    out=OUT/"fit.json"
    logs=list(dict.fromkeys(p.resolve() for p in [DEFAULT_LOG,*(args.queue_log or [])] if p.is_file()))
    ledger=fit_ledger(logs)
    OUT.mkdir(parents=True,exist_ok=True)
    atomic_write_text(OUT/"fit.md",markdown(ledger,{}))
    atomic_write_text(out,json.dumps(ledger,indent=2,allow_nan=False)+"\n")
    if any((folder/"search/selection.json").is_file() or (folder/"confirm/completion.json").is_file()
           for folder in FOLDERS.values()):
        extra=downstream(ledger)
        atomic_write_text(OUT/"evaluation.json",json.dumps(extra,indent=2,allow_nan=False)+"\n")
        atomic_write_text(OUT/"fit.md",markdown(ledger,extra))
    print(out)


if __name__=="__main__":
    main()
