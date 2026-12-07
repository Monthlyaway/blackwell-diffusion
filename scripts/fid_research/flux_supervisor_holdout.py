"""Compare frozen FLUX.1-schnell selectors on the registered MJHQ panel and share physically identical arms."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from benchmark_frozen_runs import exclusive
from blackwell_quant.runtime import ROOT, encode_manifest
from compare_flux_supervisors import (CUSTOM, SPLIT, build_protocol, label, read, read_feature, row_hash)
from paired_fid_sensitivity import paired_sensitivity
from search_fid_features import digest, fid_terms
from search_flux_gains import BASE, Campaign, save, source_metadata

SEARCH = ROOT / "results/flux/direct_fid_gains_v1"
SHARED = ROOT / "results/flux/prospective_supervisors_v1"
RADIUS = ROOT / "results/flux/radius_supervisor_v1"
OUT = ROOT / "results/flux/extended_supervisor_holdout"


def protocol():
    original, search, verify, _ = build_protocol(SEARCH)
    if original != read(SHARED/"protocol.json"):
        raise ValueError("Input protocol changed")
    design = read(SHARED/"design.json")
    save(OUT/"design.json", {**design, "extension":dict(
        source_protocol_sha256=digest(SHARED/"protocol.json"),
        search_design_sha256=digest(SEARCH/"design.json"), verification_ids_sha256=row_hash([r["id"] for r in verify]),
        verification_count=2000, source_sha256=digest(Path(__file__)),
        selectors=["query_FID_round1", "anchored_KID", "radius_adjusted", "query_FID_round2"],
        primary="Radius-adjusted first-round choice vs ordinary first-round FID, on the same 2000 complete trajectories per configuration.",
        additional="Each selector vs custom SVD32 and official NVFP4; two-round FID receives four further grid queries and is reported separately. Matching gains use the same measured images and deployment timing.",
        registration_scope="Radius adjustment motivated by the observed small-search first-round covariance terms. Register evaluation before access to validation features.",
        final5000="If a custom selector beats both custom unit and official native FID2000, advance the eligible selector with lowest FID2000 (ties follow selector order) to fresh 5000 against both controls and BF16.")}, immutable=True)
    return search, verify, design


def freeze():
    source = read(SEARCH/"selection.json")
    if source["design_sha256"] != digest(SEARCH/"design.json") or source["chosen"] != read(SEARCH/"rounds/1.json")["selected"]:
        raise ValueError("Two-round FID choice changed")
    early = read(SHARED/"selection.json")
    radial = read(RADIUS/"selection.json")
    first = read(SEARCH/"rounds/0.json")
    if (early["first_round_sha256"] != digest(SEARCH/"rounds/0.json") or radial["fid_winner"] != first["selected"]
            or radial["kid_winner"] != early["winners"]["anchored_KID_U"]):
        raise ValueError("Selectors are using different first-round candidates")
    if radial["chosen"] not in [p["gains"] for p in first["realized_search_scores"]]:
        raise ValueError("Unmeasured radius-adjusted candidate")
    roles = {"query_FID_round1":first["selected"], "anchored_KID":radial["kid_winner"],
             "radius_adjusted":radial["chosen"], "query_FID_round2":source["chosen"]}
    item = dict(roles=roles, input_sha256={str(p.relative_to(ROOT)):digest(p) for p in
          (SHARED/"selection.json", RADIUS/"selection.json", SEARCH/"selection.json", OUT/"design.json")})
    save(OUT/"selection.json",item,immutable=True)
    return roles


def verified(path, rows, design, score, role, root):
    cfg = read(path/"config.json")
    expected = {"denoising_steps":4, "resolution":1024, "generation_batch_size":1,
                "control":role, "design_sha256":digest(root/"design.json"), "gains":score["gains"]}
    if (any(cfg.get(k)!=v for k,v in expected.items()) or read(path/"manifest.json")!=rows
            or read(path/"fid.json") != score or score["count"]!=2000):
        raise ValueError(f"Incompatible evaluated native configuration at {path}")
    f, meta = read_feature(path/"features.npz",rows,score["features_sha256"],
                           {**design["feature_policy"], "config_sha256":digest(path/"config.json")})
    if meta["image_hashes"] != [digest(path/"images"/(r["filename"]+".png")) for r in rows]:
        raise ValueError(f"Image data disagree with features at {path}")
    return f


def measure(search, rows, design, roles):
    parents=read(SHARED/"confirmation.json")
    timings=read(SHARED/"latency.json")
    if (parents["selection_sha256"]!=digest(SHARED/"selection.json") or parents["count"]!=len(rows)
            or timings["design_sha256"]!=digest(SHARED/"design.json") or timings["roles"]!=parents["roles"]):
        raise ValueError("Shared controls are incomplete")
    real_path=SHARED/SPLIT/"real.npz"
    real, meta=read_feature(real_path,rows,parents["scores"]["official"]["ref_features_sha256"],design["feature_policy"])
    if meta["image_hashes"]!=[digest(Path(r["reference_image"])) for r in rows]:
        raise ValueError("Real reference identity changed")
    cached={}
    for key,s in parents["scores"].items():
        control=s["control"]
        path=SHARED/control/SPLIT/label(s["gains"])
        cached[key]=verified(path,rows,design,s,control,SHARED)
    names={**{k:label(v) for k,v in roles.items()}, "custom_unit":label(BASE), "official":"official"}
    missing={label(g):g for g in roles.values() if label(g) not in cached}
    times=dict(timings["measurements"])
    if missing:
        exclusive()
        from os import environ
        if (torch.cuda.get_device_capability()!=(12,0) or "5090" not in torch.cuda.get_device_name()
            or source_metadata("schnell", CUSTOM)!=design["source"]
            or read(SEARCH/"design.json")["generator_tf32"]!={"cudnn":torch.backends.cudnn.allow_tf32,"matmul":torch.backends.cuda.matmul.allow_tf32}
            or design["feature_policy"]["blas_thread_environment"]!={k:environ.get(k) for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")}):
            raise ValueError("Native source or execution environment changed")
        torch.set_num_threads(4)
        encode_manifest("flux",rows)
        session=Campaign(SimpleNamespace(output=OUT,model="schnell"),design,design["source"],"custom")
        for key,gains in missing.items():
            s=session.score(SPLIT,rows,gains)
            cached[key]=verified(OUT/"custom"/SPLIT/key,rows,design,s,"custom",OUT)
            marker=OUT/"timing"/(key+".json")
            if not marker.exists():
                save(marker,session.benchmark(search,gains),immutable=True)
            times[key]=read(marker)
        del session
    terms={k:fid_terms(f,real) for k,f in cached.items()}
    # Timing for unit is in the interleaved custom benchmark(s) under the "baseline" field.
    baseline_timing=next(v["baseline"] for k,v in times.items() if k!="official")
    latency={label(BASE):baseline_timing["median_seconds"], "official":times["official"]["baseline"]["median_seconds"]}
    for key in sorted(set(names.values())-set(latency)):
        latency[key]=times[key]["chosen"]["median_seconds"]
    physical={}
    contrasts={}
    pairs=[("radius_adjusted","query_FID_round1")]
    pairs.extend((role,c) for role in roles for c in ("custom_unit","official"))
    for a,b in pairs:
        ka,kb=names[a],names[b]
        key=ka+" minus "+kb
        if key not in physical:
            if ka==kb:
                physical[key]=dict(delta=0.,identical=True)
            else:
                diff=paired_sensitivity(cached[ka],cached[kb],real,groups=10,seed=20261207)
                diff.pop("omitted_indices")
                if abs(terms[ka]["fid"]-terms[kb]["fid"]-diff["full"]["difference"])>1.e-7:
                    raise ArithmeticError("Paired confirmation disagrees with standalone FID")
                physical[key]=dict(delta=diff["full"]["difference"],approximate_t95=diff["approximate_t95"],
                                   group_standard_error=diff["delete_group_se"],delete_group_deltas=diff["leave_group_out_delta"])
        contrasts[a+" minus "+b]=physical[key]
    eligible=[k for k in roles if terms[names[k]]["fid"] < min(terms[names[c]]["fid"] for c in ("custom_unit","official"))]
    winner=min(eligible,key=lambda k:terms[names[k]]["fid"]) if eligible else None
    save(OUT/"confirmation.json",dict(n=len(rows),roles=names,terms=terms,paired=contrasts,
         median_seconds=latency,timing=times,selection_sha256=digest(OUT/"selection.json"),
         final5000_role=winner,final5000_gains=roles[winner] if winner else None),immutable=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--select-only", action="store_true")
    arg=p.parse_args()
    search,verify,design=protocol()
    if not arg.prepare:
        winners=freeze()
        if not arg.select_only:
            measure(search,verify,design,winners)
