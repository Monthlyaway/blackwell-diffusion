"""Conditionally evaluate the FID128-selected native SANA K/V weights on the common MJHQ5000."""
import argparse
from collections import Counter
import fcntl
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.stats import t
import torch

from compare_flux_supervisors import read_feature
from flux_final5000 import MANIFEST, final_rows
from pixart_kv_final5000 import gate, gaussian_scores
import pixart_kv_fid_search as ordinary
from pixart_last_step_fit import read
from pixart_scope_baselines400 import timing_order, validate_timing
from promote_pixart import complete_references
import sana_masked_kv_fid as study
from sana_masked_kv_panel import OUT as PARENT, load_panels
from search_fid_features import digest
from search_gains import record

ROOT = study.ROOT
OUT = PARENT.parent / "masked_kv_final5000_v1"
BASE = study.label(study.BASE)
BASE_DESIGN = PARENT.parent / "stable_search400/design.json"


def require(ok, text):
    if not ok:
        raise ValueError(text)


def register():
    _, _, parent = load_panels()
    rows = final_rows()
    labels = study.groups(rows)
    for g in range(10):
        require(sorted(Counter(row["category"] for row, y in zip(rows, labels, strict=True) if y == g).values()) == [50]*10,
                "Final omission must remove 50 rows per MJHQ category")
    require(parent["final_manifest_sha256"] == digest(MANIFEST) and parent["deployment"] ==
            dict(steps=20,resolution=1024,guidance=4.5,batch_size=1,native_projections=200,rank=32), "Wrong SANA panel or model")
    source = read(BASE_DESIGN)
    assets = ROOT / "artifacts/models/sana"
    require(all(digest(assets / k) == v for k,v in source["base_model_sha256"].items()), "Changed SANA model assets")
    packages = {name:version(name) for name in source["packages"]}
    spec = dict(n=5000, model="SANA-1.6B", deployment=parent["deployment"], gate=parent["promotion"],
                controls="Fresh paired ordinary SVD32 and frozen K/V winner; identical ordered prompts, seeds, native kernel path and references.",
                timing="Three warmups and ten timed interleaved synchronized batch-one calls per arm on the first 13 final rows, exclude installation and PNG writing.",
                uncertainty="FP64 Gaussian plug-in FID with a shared symmetric real covariance square root. Ten paired category-balanced delete groups, two-sided t(9).",
                design_sha256=digest(PARENT/"design.json"), final_manifest_sha256=digest(MANIFEST),
                ordered_rows_sha256=study.objhash(rows), assignments_sha256=study.objhash(labels.tolist()),
                archive_sha256=parent["reference_archive_sha256"], source_config_sha256=digest(study.CONFIG),
                native_assets=source["base_model_sha256"], packages=packages, scorer=study.policy(),
                sources={str(p.relative_to(ROOT)):digest(p) for p in (Path(__file__).resolve(), Path(ordinary.__file__),
                         Path(__file__).with_name("pixart_kv_final5000.py"), Path(__file__).with_name("pixart_scope_baselines400.py"),
                         Path(__file__).with_name("flux_final5000.py"), Path(__file__).with_name("promote_pixart.py"),
                         Path(__file__).with_name("compare_flux_supervisors.py"), ROOT/"scripts/paired_fid_sensitivity.py")})
    if not (OUT/"protocol.json").exists():
        require(not any((PARENT / p).exists() for p in ("selection.json", "probes128/execution.json"))
                and not any((OUT/k).exists() for k in ("selection.json","execution.json","completion.json")),
                "Register final protocol before SANA search generation")
    record(OUT/"protocol.json",spec,immutable=True)
    return rows,spec


def bind():
    root, search, confirm, proposals, impl = study.prepare()
    require(root == PARENT and impl["scorer"] == study.policy(), "Invalid SANA parent implementation or Clean-FID scorer")
    source = dict(protocol_sha256=digest(OUT/"protocol.json"), implementation_sha256=digest(PARENT/"fid_implementation.json"),
                  weights_sha256=digest(PARENT/"proposals.safetensors"), calibration_sha256=digest(PARENT/"calibration_receipt.json"),
                  state_fingerprint=impl["state_fingerprint"], physical_sha256=impl["physical_sha256"])
    record(OUT/"implementation.json",source,immutable=True)
    return search,confirm,proposals,impl


def embedding_hash(rows):
    folder = ROOT/"artifacts/embeddings/sana"
    return study.objhash([digest(folder/(study.encoder_cache_key(r)+".pt")) for r in rows])


def replay_parent_panel(stage, rows, arms, impl, binding):
    folder = PARENT/stage
    expected = dict(stage=stage, ordered_rows_sha256=study.objhash(rows), arms=arms,
                    physical={a:impl["physical_sha256"][a] for a in arms}, **binding)
    require(read(folder/"execution.json") == expected, "Changed SANA parent deployment at "+stage)
    return study.measure(folder,rows,arms,digest(folder/"execution.json"),impl["scorer"])


def close_scores(stored, measured):
    if set(stored) != set(measured):
        return False
    return all(set(stored[a]) == set(measured[a]) and all(np.isclose(stored[a][k], measured[a][k], rtol=1e-10, atol=1e-7)
               for k in measured[a]) for a in measured)


def same_report(stored, measured):
    return all(stored[k] == v for k,v in measured.items() if k!="scores") and close_scores(stored["scores"],measured["scores"])


def freeze(search, confirm, impl):
    ids = impl["physical_sha256"]
    selection = read(PARENT/"selection.json")
    decision = read(PARENT/"confirmation.json")
    proposal = read(PARENT/"proposal.json")
    gpu = read(PARENT/"probes128/execution.json")["gpu"]
    require("5090" in gpu, "Expected an RTX 5090 search run")
    def binding(rows,stage):
        return dict(implementation_sha256=digest(PARENT/"fid_implementation.json"), gpu=gpu, embeddings_sha256=embedding_hash(rows),
                    references_sha256=impl["reference_hashes"][stage])
    first,aliases = study.physical_arms(study.PROBES,ids)
    train = binding(search,"search")
    banks, report = replay_parent_panel("probes128",search,list(first),impl,train)
    require(same_report(proposal["probes"],report) and same_report(selection["reports"]["probes"],report)
            and proposal["implementation_sha256"] == train["implementation_sha256"], "Changed original FID128 probes")
    point, predicted = study.predict({p:banks[aliases[study.label(p)]] for p in study.PROBES},banks["reference"])
    tested = list(dict.fromkeys((*study.PROBES,point)))
    arms,aliases = study.physical_arms(tested,ids)
    new = [a for a in arms if a not in first]
    require(proposal["point"] == list(point) and proposal["physical"] == ids[study.label(point)]
            and proposal["new_physical"] == bool(new) and set(predicted)==set(proposal["predicted"])
            and all(np.isclose(v,proposal["predicted"][a],rtol=1e-10,atol=1e-7) for a,v in predicted.items()),
            "Parent adaptive FID proposal changed")
    scores = dict(report["scores"])
    if new:
        extra, adaptive = replay_parent_panel("adaptive128",search,new,impl,dict(train,proposal_sha256=digest(PARENT/"proposal.json")))
        require(np.array_equal(extra["reference"],banks["reference"]) and same_report(selection["reports"]["adaptive"],adaptive),
                "Adaptive search panel does not reproduce")
        scores.update(adaptive["scores"])
    winner = study.select(tested,aliases,scores)
    selected = aliases[study.label(winner)]
    sha = digest(PARENT/"selection.json")
    require(selection["n"]==128 and selection["winner"]==selected and selection["gains"]==list(winner) and selection["aliases"]==aliases
            and selection["physical_sha256"]==ids[selected] and selection["proposal_sha256"]==digest(PARENT/"proposal.json")
            and close_scores(selection["scores"],scores), "Packed FID128 winner does not reproduce")
    arms = list(dict.fromkeys((BASE, selected)))
    banks, measured = replay_parent_panel("confirm400",confirm,arms,impl,dict(binding(confirm,"confirm"),selection_sha256=sha))
    timing = read(PARENT/"confirm400/latency.json")
    validate_timing(timing,arms,confirm,measured["run"],timing_order(confirm,arms))
    times = timing["median_seconds"]
    scores = measured["scores"]
    delta = scores[selected]["fid"] - scores[BASE]["fid"]
    advance = gate(ids[selected] != ids[BASE],scores[selected]["fid"],scores[BASE]["fid"],times[selected],times[BASE])
    roles = dict(baseline=BASE,selected=selected)
    require(same_report(decision,measured) and decision["complete"] and decision["n"]==400 and decision["roles"]==roles
            and decision["gains"]==list(winner) and decision["selection_sha256"]==sha and decision["advance"]==advance
            and decision["latency_sha256"]==digest(PARENT/"confirm400/latency.json") and decision["median_seconds"]==times
            and decision["latency_ratio"]==times[selected]/times[BASE] and decision["group_assignments_sha256"]==study.objhash(study.groups(confirm).tolist())
            and abs(decision["candidate_minus_base"]["full"]["delta"]["fid"]-delta)<1e-7, "FID400 promotion does not reproduce")
    expected_end=dict(status="measured",n=400,advance=advance,selection_sha256=sha,
                      confirmation_sha256=digest(PARENT/"confirmation.json"),latency_sha256=decision["latency_sha256"])
    require(read(PARENT/"completion.json")==expected_end, "Parent FID400 completion is inconsistent")
    frozen_scores = decision["scores"]
    return dict(advance=advance, roles=roles, gains=list(winner), packed_sha256={a:ids[a] for a in arms},
                fid400={a:frozen_scores[a]["fid"] for a in arms}, delta400=frozen_scores[selected]["fid"]-frozen_scores[BASE]["fid"],
                seconds400=times, latency_ratio400=times[selected]/times[BASE],
                parent_completion_sha256=digest(PARENT/"completion.json"), parent_receipts=expected_end,
                implementation_sha256=digest(OUT/"implementation.json"))


def estimates(banks, real, labels, roles):
    require(set(banks)==set(roles.values()) and len(banks)==2 and set(roles)=={"selected","baseline"}
            and len(labels)==len(real) and Counter(labels.tolist())=={g:len(labels)//10 for g in range(10)}
            and real.ndim==2 and all(x.shape==real.shape and np.isfinite(x).all() for x in banks.values())
            and np.isfinite(real).all(), "Final features or paired deletion groups are inconsistent")
    slices = [slice(None),*(labels!=g for g in range(10))]
    terms = [gaussian_scores(banks,real,idx) for idx in slices]
    diffs = [item[roles["selected"]]["fid"]-item[roles["baseline"]]["fid"] for item in terms]
    d = np.array(diffs[1:])
    se = float(np.sqrt(.9*np.square(d-d.mean()).sum()))
    margin = float(t.ppf(.975,9)*se)
    return dict(scores=terms[0],deleted_scores=terms[1:],contrasts=dict(selected_minus_baseline=dict(
                delta=diffs[0], delete_group_deltas=diffs[1:], se=se, approximate_t95=[diffs[0]-margin,diffs[0]+margin])))


def final_banks(rows, arms, scorer, run, deployment):
    folder = OUT/"ordinary"
    order = ordinary.orders(rows,arms,"sana-masked-kv/final5000")
    receipts = []
    for i,row in enumerate(rows,1):
        previously_saved = (folder/"rows"/(row["filename"]+".json")).is_file()
        receipts.append(ordinary.row_images(folder,row,order[row["id"]],run,None if previously_saved else deployment))
        if i%100==0:
            print(f"SANA ordinary FID5000 {i}/{len(rows)}",flush=True)
    receipt_sha = study.objhash(receipts)
    evaluator = ordinary.ImageEvaluator(device="cuda",batch_size=8) if deployment is not None else None
    banks, hashes = {}, {}
    for arm in ["reference",*arms]:
        files = [Path(r["reference_image"]) if arm=="reference" else folder/"images"/arm/(r["filename"]+".png") for r in rows]
        path = folder/"features"/(arm+".npz")
        meta = dict(run=run,source=arm,ordered_receipts_sha256=receipt_sha)
        if not path.exists() and evaluator is not None:
            with ordinary.score_precision():
                ordinary.cache_features(path,evaluator,rows,files,scorer,meta)
        hashes[arm] = digest(path)
        banks[arm],_ = read_feature(path,rows,hashes[arm],dict(scorer,**meta,image_hashes=[digest(p) for p in files]))
        require(banks[arm].dtype==np.float32, "Expected FP32 clean Inception features")
    return banks,dict(feature_sha256=hashes,ordered_receipts_sha256=receipt_sha,order_sha256=study.objhash(order))


def measure(rows,spec,decision,proposals,impl,replay):
    require(complete_references(rows)==spec["archive_sha256"], "Final JPEGs differ from the registered MJHQ archive")
    roles=decision["roles"]
    arms=list(roles.values())
    deployment=None
    if replay:
        gpu=read(OUT/"execution.json")["gpu"]
    else:
        require(torch.cuda.get_device_capability()==(12,0), "SANA native final requires SM120")
        study.exclusive()
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=True
        torch.set_num_threads(4)
        study.encode_manifest("sana",rows)
        gpu=torch.cuda.get_device_name()
        deployment=study.NativeSANA(proposals,impl["physical_sha256"])
    require("5090" in gpu and len(set(arms))==2, "Final requires an RTX 5090 and two distinct physical arms")
    execution=dict(protocol_sha256=digest(OUT/"protocol.json"),implementation_sha256=digest(OUT/"implementation.json"),
                   selection_sha256=digest(OUT/"selection.json"),gpu=gpu,matmul_tf32=False,cudnn_tf32=True,
                   packed_sha256=decision["packed_sha256"],roles=roles,embeddings_sha256=embedding_hash(rows),
                   references_sha256=study.objhash([digest(Path(r["reference_image"])) for r in rows]))
    record(OUT/"execution.json",execution,immutable=True)
    run=digest(OUT/"execution.json")
    banks,proof=final_banks(rows,arms,spec["scorer"],run,deployment)
    if replay:
        require((OUT/"latency.json").is_file(), "Missing completed final timing data")
    times=ordinary.benchmark(OUT,deployment,rows,arms,run)
    real=banks.pop("reference")
    summary=estimates(banks,real,study.groups(rows),roles)
    result=dict(n=len(rows),run=run,roles=roles,gains=decision["gains"],packed_sha256=decision["packed_sha256"],
                selection_sha256=execution["selection_sha256"],latency_sha256=digest(OUT/"latency.json"),
                median_seconds=times,latency_ratio=times[roles["selected"]]/times[BASE],**proof,**summary)
    if replay:
        # Eigensolvers may round their last digits differently at another BLAS thread count.
        previous=read(OUT/"confirmation.json")
        require(all(previous[k]==v for k,v in result.items() if k not in summary) and close_scores(previous["scores"],summary["scores"])
                and len(previous["deleted_scores"])==10 and all(close_scores(a,b) for a,b in zip(previous["deleted_scores"],summary["deleted_scores"]))
                and all(np.allclose(np.asarray(v),previous["contrasts"]["selected_minus_baseline"][k],rtol=1e-10,atol=1e-7)
                        for k,v in summary["contrasts"]["selected_minus_baseline"].items()),"Final paired FID or timing failed to reproduce")
    else:
        record(OUT/"confirmation.json",result,immutable=True)


def run(stage):
    rows,spec=register()
    if stage=="prepare":
        return
    search,confirm,proposals,impl=bind()
    if stage=="bind":
        return
    decision=freeze(search,confirm,impl)
    if stage=="verify":
        require((OUT/"selection.json").is_file() and (OUT/"completion.json").is_file(), "Missing final decision or completion")
    record(OUT/"selection.json",decision,immutable=True)
    end=dict(status="not_advanced",n=0,selection_sha256=digest(OUT/"selection.json"),protocol_sha256=digest(OUT/"protocol.json"))
    if decision["advance"]:
        replay=stage=="verify" or (OUT/"confirmation.json").is_file()
        measure(rows,spec,decision,proposals,impl,replay)
        end.update(status="measured",n=len(rows),run=digest(OUT/"execution.json"),confirmation_sha256=digest(OUT/"confirmation.json"),
                   latency_sha256=digest(OUT/"latency.json"))
    else:
        require(not any((OUT/k).exists() for k in ("ordinary","execution.json","confirmation.json","latency.json")), "Images conflict with closed FID400 gate")
    record(OUT/"completion.json",end,immutable=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("prepare","bind","run","verify"))
    args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/".lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.stage)
