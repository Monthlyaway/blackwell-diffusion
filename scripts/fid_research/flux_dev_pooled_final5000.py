"""Conditional ordinary FLUX.1-dev FID5000 for the pooled FID256/real2500 selector."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
from pathlib import Path
from unittest.mock import patch

import flux_dev_final5000 as old
import flux_dev_pooled_fid as pooled
import pixart_poll_winner as poll
from audit_next_round_data import lexical
from search_flux_gains import save

OUT=pooled.OUT.parent/"pooled_fid_final5000_v1"
read,digest=old.read,old.digest


def archive(paths):
    return {str(p.relative_to(old.ROOT)):digest(p) for p in paths}


def registered_sources():
    directory=Path(__file__).resolve().parent
    names=("flux_dev_pooled_final5000.py","flux_dev_final5000.py","flux_dev_pooled_fid.py","flux_dev_pooled_panel.py",
           "flux_dev_pooled_screen.py","flux_final5000.py","compare_flux_supervisors.py","promote_pixart.py","search_flux_gains.py",
           "pixart_poll_winner.py","pixart_kv_fid_search.py")
    return archive([*(directory/s for s in names),old.ROOT/"scripts/paired_fid_sensitivity.py",old.ROOT/"scripts/search_fid_features.py"])


def final_started():
    return any((OUT/s).exists() for s in ("design.json","official","final5000","timings","latency.json","confirmation.json"))


def register():
    pooled.panel.register()
    study=read(pooled.SOURCE/"design.json")
    baseline=read(old.OUT/"protocol.json")["design"]
    original=read(pooled.SOURCE/"selection.json")
    screen=read(pooled.OUT/"challenger.json")
    rows=old.final_rows()
    search=read(Path(study["search"]["path"]))[:128]
    confirm=read(Path(study["confirm"]["path"]))[:256]
    extra=read(pooled.OUT/"new_fit128.json")
    real=read(pooled.panel.PANELS/"real_fit2500/manifest.json")
    if (len(rows),len(search),len(confirm),len(extra),len(real))!=(5000,128,256,128,2500):
        raise ValueError("Wrong final, training or development cohort")
    final_ids={r["id"] for r in rows}
    final_texts={lexical(r["prompt"]) for r in rows}
    if any(r["id"] in final_ids or lexical(r["prompt"]) in final_texts for r in [*search,*confirm,*extra,*real]):
        raise ValueError("Final and development panels overlap")
    if (baseline["final_manifest_sha256"]!=digest(old.MANIFEST) or baseline["final_ids_sha256"]!=old.row_hash([r["id"] for r in rows])
            or baseline["search_design_sha256"]!=digest(pooled.SOURCE/"design.json") or baseline["feature_policy"]!=study["feature_policy"]
            or baseline["dev_source"]!=study["source"]["official"] or tuple(original["chosen"])!=old.BASE
            or any(digest(old.ROOT/p)!=h for p,h in study["source_sha256"].items())
            or screen["matched_winner"]!=original["chosen"] or screen["protocol"]!=digest(pooled.OUT/"protocol.json")
            or tuple(screen["challenger"])==old.BASE):
        raise ValueError("Incompatible native dev protocol, common final or original search")
    parents=archive([pooled.OUT/s for s in ("protocol.json","implementation.json","challenger.json","new_fit128.json")]
                    +[old.OUT/"protocol.json",pooled.SOURCE/"design.json",pooled.SOURCE/"selection.json",
                      old.MANIFEST,old.ROOT/"artifacts/data/image_assets.json"])
    plan=dict(model="FLUX.1-dev",n=5000,final_manifest_sha256=digest(old.MANIFEST),final_ids_sha256=baseline["final_ids_sha256"],
              input_sources=parents,implementation=registered_sources(),feature_policy=study["feature_policy"],
              timing_prompt_sha256=digest(Path(study["search"]["path"])),challenger=screen["challenger"],latency_ratio_limit=old.LIMIT,
              gate="Freeze before the second 128 training prompts. Advance the pooled FID256/real2500 winner only if its "
                   "non-unit gains strictly beat official unit gains on the separate ordinary FID256 at a matched median "
                   "latency no greater than 1.05 times official. An identical or failed candidate generates zero final images.",
              deployment="Use the published official 304-group native NVFP4/Rank32 base, 50 steps, 1024 pixels, guidance 3.5, "
                         "text length 512 and batch one. Score official and frozen winner on all common 5000 prompt/seed and "
                         "reference pairs. Generate 5000 quality images per arm, alternately benchmark the two native settings "
                         "for 3 warmup and 10 timed cached-embedding calls, and time BF16 separately on the same prompts.",
              uncertainty=dict(groups=10,seed=old.GROUP_SEED,metric="matched clean FID, paired delete-group t(9) sensitivity"),
              comparison="The previous matched-FID search froze official unit gains. BF16 contributes latency only to this final.")
    path=OUT/"protocol.json"
    if path.is_file():
        if read(path)["plan"]!=plan:
            raise ValueError("Changed preregistered pooled dev final")
    else:
        started=[pooled.OUT/s for s in ("extra128","selection.json","confirm","completion.json")]
        with (pooled.OUT/".run.lock").open("rb") as lock:
            fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
            if any(p.exists() for p in started) or final_started() or (OUT/"selection.json").exists():
                raise ValueError("Preregister before the pooled second training bank")
            save(path,dict(plan=plan,registered_utc=datetime.now(timezone.utc).isoformat(),extra_fit_started=False),immutable=True)
    return study,rows,search


def read_decision():
    """Authenticate the measured development scores and co-timing, without creating a missing result."""
    root=pooled.OUT
    files=[root/s for s in ("protocol.json","implementation.json","challenger.json","extra128/execution.json",
                            "selection.json","confirm/execution.json","completion.json")]
    files.extend(pooled.SOURCE/s for s in ("design.json","selection.json","confirmation.json","latency.json"))
    for p in files:
        if not p.is_file():
            raise FileNotFoundError(f"Awaiting measured pooled FID256: {p}")
    report=read(root/"completion.json")
    clock=old.ROOT/report["clock"]
    if not clock.is_file() or digest(clock)!=report["clock_sha256"]:
        raise ValueError("Missing or changed FID256 timing")
    def frozen(path,obj,immutable=False):
        if not path.is_file() or read(path)!=obj:
            raise ValueError(f"Changed frozen pooled source at {path}")
    benchmark=pooled.images.benchmark
    def measured_clock(folder,deployment,rows,arms,run):
        if deployment is not None or not (folder/"latency.json").is_file():
            raise ValueError("Cannot replay missing FID256 timing")
        return benchmark(folder,None,rows,arms,run)
    with ExitStack() as stack:
        for module,key in ((pooled,"save"),(pooled.panel,"save"),(poll,"record"),(pooled.images,"record")):
            stack.enter_context(patch.object(module,key,frozen))
        stack.enter_context(patch.object(pooled.images,"benchmark",measured_clock))
        stack.enter_context(patch.object(pooled,"NativeGains",side_effect=ValueError("Missing pooled source images")))
        pooled.confirm(pooled.bind())
    sel=read(root/"selection.json")
    chosen=sel["gains"]
    gains=report["points"]
    quality={k:report["scores"][a] for k,a in (("selected",pooled.POOLED),("official",pooled.UNIT))}
    seconds={k:report["median_seconds"][a] for k,a in (("selected",pooled.POOLED),("official",pooled.UNIT))}
    if (report["status"]!="measured" or report["n"]!=256 or sel["n"]!=256 or sel["real_n"]!=2500
            or report["selection"]!=digest(root/"selection.json") or chosen!=gains[pooled.POOLED] or tuple(gains[pooled.UNIT])!=old.BASE
            or tuple(gains[pooled.MATCHED])!=old.BASE or min(seconds.values())<=0):
        raise ValueError("Inconsistent held-out FID256 or official comparison")
    ratio=seconds["selected"]/seconds["official"]
    advance=old.verdict(chosen,quality["selected"],quality["official"],ratio)
    status="inherited" if tuple(chosen)==old.BASE else "advanced" if advance else "not_advanced"
    d=dict(status=status,advance=advance,chosen=chosen,confirmation_fid=quality,median_seconds=seconds,latency_ratio=ratio,
           protocol_sha256=digest(OUT/"protocol.json"),sources=archive([*files,clock]))
    if (OUT/"selection.json").exists() and read(OUT/"selection.json")!=d:
        raise ValueError("Frozen pooled final promotion differs from its verified development result")
    return d


def select():
    proposed=read_decision()
    path=OUT/"selection.json"
    if not path.exists() and final_started():
        raise ValueError("Freeze the pooled candidate before generating final outputs")
    save(path,proposed,immutable=True)
    if not proposed["advance"]:
        if final_started():
            raise ValueError("Closed pooled gate has final generation artifacts")
        save(OUT/"completion.json",dict(status=proposed["status"],n=0,new_images=0,
             selection_sha256=digest(path),protocol_sha256=proposed["protocol_sha256"]),immutable=True)
    return proposed


def verify_measurement(study,rows,search,decision,cache=None):
    """Read back frozen images, full FID, paired deletions and raw deployment timing on CPU."""
    scores_path,timing_path=OUT/"confirmation.json",OUT/"latency.json"
    scores,clock,design=map(read,(scores_path,timing_path,OUT/"design.json"))
    dh=digest(OUT/"design.json")
    real,ref_sha=old.reference(OUT,study,"final5000",rows)
    ref_archive=read(old.ROOT/"artifacts/data/image_assets.json")["files"][0]
    if (not decision["advance"] or scores["gains"]!=decision["chosen"] or scores["n"]!=len(rows)
            or design["protocol_sha256"]!=decision["protocol_sha256"] or design["source"]!=study["source"]
            or design["selection_sha256"]!=digest(OUT/"selection.json") or scores["selection_sha256"]!=design["selection_sha256"]
            or scores["reference_sha256"]!=ref_sha or scores["design_sha256"]!=dh or clock["design_sha256"]!=dh
            or design["feature_policy"]!=study["feature_policy"] or design["final_manifest_sha256"]!=digest(old.MANIFEST)
            or design["reference_archive_sha256"]!=ref_archive["sha256"]
            or design["ordered_embedding_sha256"]!=old.row_hash([digest(old.flux_dev.embedding_path(r)) for r in rows+search[:13]])
            or (design["steps"],design["text_length"],design["guidance"],design["resolution"])!=(50,512,3.5,1024)
            or "5090" not in design["device"]):
        raise ValueError("Changed dev final scheme, selection, reference, embeddings or execution")
    roles={"official":list(old.BASE),"selected":decision["chosen"]}
    if set(scores["scores"])!=set(roles) or set(clock["measurements"])!=set(roles)|{"bf16"}:
        raise ValueError("Missing dev final arm")
    banks={a:old.verified_features(OUT,study,"final5000",g,rows,scores["scores"][a],real,ref_sha,False) for a,g in roles.items()}
    raw=read(OUT/"timings/native.json")
    times=clock["measurements"]
    if (raw!=dict(design_sha256=dh,raw=dict(baseline=times["official"],chosen=times["selected"])) or
            times["bf16"]!=read(OUT/"timings/bf16.json") or times["bf16"]["design_sha256"]!=dh):
        raise ValueError("Changed final timing session")
    bf=old.timing_value(dict(times["bf16"],gains=[]),[],search)
    speedup={a:bf/old.timing_value(times[a],g,search) for a,g in roles.items()}
    if speedup!=clock["speedup_over_bf16"]:
        raise ValueError("Changed latency ratio")
    key="pooled-dev-final/"+old.row_hash([decision["protocol_sha256"],ref_sha,*[scores["scores"][a]["features_sha256"] for a in roles]])
    if cache is None or key not in cache:
        paired=old.paired_sensitivity(banks["selected"],banks["official"],real,10,old.GROUP_SEED)
        paired.pop("omitted_indices")
        if cache is not None:
            cache[key]=paired
    else:
        paired=cache[key]
    if any(abs(paired["full"][k]-scores["scores"][a]["fid"])>1.e-6 for k,a in (("candidate","selected"),("control","official"))):
        raise ValueError("Full FID differs from the independent final images")
    # The producer also uses this tolerant comparison when recomputing exact FID.
    poll.store_result(scores_path,dict(scores,paired_selected_minus_official=paired))
    return scores,clock


def evaluate(study,rows,search):
    if not (OUT/"selection.json").is_file():
        raise ValueError("Run select before pooled final evaluation")
    d=select()
    if not d["advance"]:
        return
    if not (OUT/"completion.json").exists() and not all((OUT/p).is_file() for p in ("confirmation.json","latency.json")):
        if old.source_metadata("dev",None)!=study["source"]:
            raise ValueError("Official dev checkpoint changed")
        with patch.object(old,"OUT",OUT):
            old.measured(study,rows,search,d)
    else:
        verify_measurement(study,rows,search,d)
    save(OUT/"completion.json",dict(status="measured",n=len(rows),new_images=2*len(rows),selection_sha256=digest(OUT/"selection.json"),
        protocol_sha256=d["protocol_sha256"],confirmation_sha256=digest(OUT/"confirmation.json"),latency_sha256=digest(OUT/"latency.json")),
        immutable=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("register","select","evaluate"))
    stage=parser.parse_args().stage
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/".lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        study,rows,search=register()
        if stage=="select":
            print(select()["status"])
        elif stage=="evaluate":
            evaluate(study,rows,search)
        else:
            print("Registered",OUT/"protocol.json")


if __name__=="__main__":
    main()
