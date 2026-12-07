"""Measure equal-budget fixed-reference FID and KID updates on a fresh PixArt FID400 panel."""
import argparse
import fcntl
from pathlib import Path
from statistics import median
import time

import numpy as np
from safetensors.torch import load_file
from scipy.stats import t
import torch

from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import ImageEvaluator
from blackwell_quant.runtime import ROOT, embedding_provenance, encode_manifest, encoder_cache_key, generate_one, load_pipeline, replace_layers
from pixart_bias_search import score_precision
from pixart_fid_kid_panel400 import FITS, OUT, PARENT, orders, register
from pixart_last_step_fit import CONFIG, STATE, read, sha_tensor
from pixart_last_step_paired2000 import T5, objhash
from pixart_reference_confirm import exact_render
from pixart_terminal_gradient import digest, record
from pixart_terminal_packed import capture_packed
from pixart_terminal_up import canonical_up, replay_up
from pixart_up_confirm import InstalledUp
from promote_pixart import complete_references
from run_experiments import state_fingerprint
from search_fid_features import cache_features, fid_terms
from single_image_io import atomic_save_png


MODES = ("ordinary","paired")
ROLES = ("svd32","fid","kid")
CONTRASTS = (("kid","fid"),("fid","svd32"),("kid","svd32"))


def bind(spec):
    designs = {}
    for role, folder in FITS.items():
        path = folder/"design.json"
        lock = read(path)["design"]
        if (lock["parent"] != spec["train_parent_sha256"] or lock["training"] != spec["training_400_sha256"]
                or lock["development"] != spec["development_160_sha256"] or lock["fractions"] != spec["fractions"]
                or lock["settings"] != spec["settings"] or lock["original_up_sha256"] != spec["original_up_sha256"]
                or lock["real_protocol_sha256"] != spec["real_protocol_sha256"] or lock["budget"]["physical_vjps"] != 400
                or any(digest(Path(__file__).with_name(k)) != v for k,v in lock["source"].items())):
            raise ValueError(f"Different training budget, code or parameterization for {role}")
        designs[role] = digest(path)
    kd = read(FITS["kid"]/"design.json")["design"]
    if kd["paired_fid_study_sha256"] != designs["fid"] or kd["real_features_sha256"] != spec["real_feature_sha256"]:
        raise ValueError("KID fitting does not target the registered FID experiment's reference data")
    source = read(CONFIG)
    if (source["execution_kind"] != "native" or source["backend"] != "native"
            or (source["denoising_steps"],source["resolution"],source["batch_size"]) != (20,1024,1)
            or source["state_fingerprint"] != state_fingerprint(STATE)
            or source["encoder_provenance"] != embedding_provenance("pixart")
            or any(digest(ROOT/"src/blackwell_quant"/k)!=v for k,v in source["runtime_sha256"].items())):
        raise ValueError("Original physical generator changed")
    parent = read(PARENT/"design.json")["design"]
    model = ROOT/"artifacts/models/pixart"
    if any(digest(model/p)!=h for p,h in parent["deployed_model_files"].items()):
        raise ValueError("Frozen PixArt model components changed")
    files = [Path(__file__).name,"pixart_fid_kid_panel400.py","pixart_reference_confirm.py","pixart_terminal_packed.py",
             "pixart_terminal_up.py","pixart_up_confirm.py","pixart_last_step_paired2000.py","promote_pixart.py"]
    identity = dict(protocol_sha256=digest(OUT/"protocol.json"), fit_design_sha256=designs,
        native_config_sha256=digest(CONFIG), native_state_fingerprint=source["state_fingerprint"],
        source={f:digest(Path(__file__).with_name(f)) for f in files},
        shared_source={f:digest(ROOT/"scripts"/f) for f in ("single_image_io.py","search_fid_features.py")},
        deployment_check="Two extra ordinary trajectories per distinct trained non-unit arm check exact native FF, "
                         "terminal latent, decoded tensor and RGB against its own captured replay before measurement.")
    path = OUT/"implementation.json"
    if not path.exists() and (OUT/"execution.json").exists():
        raise ValueError("Missing implementation identity for an existing run")
    record(path,identity,immutable=True)
    return designs


def freeze(spec, designs):
    role_to_arm, weights, evidence = {}, {}, {}
    ids = {}
    for role,folder in FITS.items():
        fitpath = folder/"fit_selection.json"
        fit = read(fitpath)
        ckpt = folder/"frozen_up.safetensors"
        trials = fit["training"]
        values = [p[role] for p in trials]
        if (fit["design_sha256"] != designs[role] or fit["checkpoint_sha256"] != digest(ckpt)
                or fit["reference_features_sha256"] != spec["real_feature_sha256"]
                or [p["fraction"] for p in trials] != spec["fractions"]
                or not np.isfinite(values).all() or fit["fit_winner_index"] != int(np.argmin(values))):
            raise ValueError(f"Changed training selection for {role}")
        selected = trials[fit["fit_winner_index"]]
        tensors = load_file(str(ckpt), device="cpu")
        if (set(tensors) != {"logical_up","original_up"} or any(v.shape != (1152,32) or v.dtype != torch.bfloat16
                or not torch.isfinite(v).all() for v in tensors.values()) or fit["fraction"] != selected["fraction"]
                or sha_tensor(tensors["logical_up"]) != selected["weight"]
                or sha_tensor(tensors["original_up"]) != trials[0]["weight"] or trials[0]["weight"] != spec["original_up_sha256"]):
            raise ValueError(f"Wrong frozen native BF16 weights for {role}")
        if not weights:
            weights["svd32"] = tensors["original_up"]
            ids[trials[0]["weight"]] = "svd32"
            role_to_arm["svd32"] = "svd32"
        if not torch.equal(weights["svd32"], tensors["original_up"]):
            raise ValueError("Training origins differ")
        wid = selected["weight"]
        arm = ids.setdefault(wid,role)
        weights.setdefault(arm,tensors["logical_up"])
        if not torch.equal(weights[arm],tensors["logical_up"]):
            raise ValueError("Physical alias disagrees")
        role_to_arm[role] = arm
        evidence[role] = dict(fit_selection_sha256=digest(fitpath),checkpoint_sha256=digest(ckpt),
                              winner_index=fit["fit_winner_index"],fraction=selected["fraction"],loss=selected[role],weight=wid)
    selection = dict(protocol_sha256=digest(OUT/"protocol.json"), implementation_sha256=digest(OUT/"implementation.json"),
        fit_design_sha256=designs, role_to_arm=role_to_arm, weights={k:sha_tensor(v) for k,v in weights.items()}, fits=evidence)
    record(OUT/"selection.json",selection,immutable=True)
    return role_to_arm, weights


def img_path(mode,arm,row):
    return OUT/mode/arm/(row["filename"]+".png")


def published(row, arms, order, run):
    receipt = OUT/"rows"/(row["filename"]+".json")
    if not receipt.exists():
        return False
    info = read(receipt)
    keys = {mode+"/"+arm for mode in MODES for arm in arms}
    if (info["run"]!=run or info["id"]!=row["id"] or info["seed"]!=row["seed"] or info["order"]!=order
            or not info["original_replay_exact_rgb"] or set(info["image_hashes"])!=keys):
        raise ValueError("Invalid intervention row receipt")
    return all((p:=img_path(mode,arm,row)).is_file() and digest(p)==info["image_hashes"][mode+"/"+arm]
               for mode in MODES for arm in arms)


def ordinary(pipe, ctrl, arm, row):
    if arm=="svd32":
        return generate_one(pipe,"pixart",row,1024,20)
    return ctrl[arm].render("ordinary_last_step",row)


def render(pipe, ctrl, weights, rows, order_by_id, run, ev):
    for index,row in enumerate(rows):
        order = order_by_id[row["id"]]
        if published(row,weights,order,run):
            continue
        outputs = {}
        for arm in order:
            if arm!="capture":
                outputs["ordinary",arm] = ordinary(pipe,ctrl,arm,row)
                continue
            cap, base = capture_packed(pipe,row,20,1024)
            for name,w in weights.items():
                img, _ = replay_up(pipe,cap,w,ev)
                if name=="svd32" and not np.array_equal(np.asarray(img),np.asarray(base)):
                    raise ValueError("Zero intervention changed the captured trajectory RGB")
                outputs["paired",name] = img
            del cap
        hashes = {}
        for (mode,name),img in outputs.items():
            path=img_path(mode,name,row)
            path.parent.mkdir(parents=True,exist_ok=True)
            atomic_save_png(img,path)
            hashes[mode+"/"+name] = digest(path)
        record(OUT/"rows"/(row["filename"]+".json"),dict(run=run,id=row["id"],seed=row["seed"],order=order,
               original_replay_exact_rgb=True,image_hashes=hashes))
        if (index+1)%25==0:
            print("FID/KID head-to-head",index+1,"/",len(rows),flush=True)


def score(rows, labels, role_to_arm, weights, schedule, run, ev, scoring):
    if not all(published(row,weights,schedule[row["id"]],run) for row in rows):
        raise ValueError("Incomplete physical arm rows")
    row_sha = objhash([digest(OUT/"rows"/(r["filename"]+".json")) for r in rows])
    features, hashes = {}, {}
    with score_precision():
        arms = [("reference",None)] + [(mode,arm) for mode in MODES for arm in weights]
        for mode,arm in arms:
            key = "reference" if arm is None else mode+"/"+arm
            images = [Path(r["reference_image"]) if arm is None else img_path(mode,arm,r) for r in rows]
            path = OUT/"features"/(key+".npz")
            features[key] = cache_features(path,ev,rows,images,scoring,dict(run=run,source=key,ordered_receipts_sha256=row_sha))
            hashes[key] = digest(path)
    ref = features.pop("reference")
    scores, deleted = {}, {}
    for key,x in features.items():
        scores[key] = fid_terms(x,ref)
        deleted[key] = np.array([fid_terms(x[labels!=g],ref[labels!=g])["fid"] for g in range(10)])
    deltas = {}
    for mode in MODES:
        for a,b in CONTRASTS:
            ka,kb = [mode+"/"+role_to_arm[k] for k in (a,b)]
            center = scores[ka]["fid"]-scores[kb]["fid"]
            v = deleted[ka]-deleted[kb]
            se = float(np.sqrt(.9*np.square(v-v.mean()).sum()))
            margin = float(t.ppf(.975,9)*se)
            deltas[f"{mode}/{a}_minus_{b}"] = dict(candidate=ka,control=kb,delta=center,delete_group_deltas=v.tolist(),
                                                   se=se,approximate_t95=[center-margin,center+margin])
    record(OUT/"fid.json", dict(run=run, count=len(rows), primary="paired/kid_minus_fid",groups=10,
           physical_fid=scores,role_to_arm=role_to_arm,contrasts=deltas,feature_sha256=hashes,
           ordered_receipts_sha256=row_sha),immutable=True)


def benchmark(pipe, ctrl, arms, rows, run):
    # Ten timed rows, one per category. A distinct deterministic schedule balances the
    # physical arms' order over the timed group independently of the three warmups.
    cohort = rows[:13]
    schedules = {}
    for tag,part in (("warmup",cohort[:3]),("timed",cohort[3:13])):
        uniform = [dict(r,category="timing") for r in part]
        schedules.update(orders(uniform,arms,"latency/"+tag))
    path = OUT/"latency.json"
    if not path.exists():
        samples = {arm:[] for arm in arms}
        for i,row in enumerate(cohort):
            for arm in schedules[row["id"]]:
                exclusive()
                torch.cuda.synchronize()
                start = time.perf_counter()
                im = ordinary(pipe,ctrl,arm,row)
                torch.cuda.synchronize()
                seconds = time.perf_counter()-start
                del im
                if i>=3:
                    samples[arm].append(dict(id=row["id"],seed=row["seed"],seconds=seconds))
        record(path,dict(run=run,warmup=3,timed=10,order=schedules,samples=samples,
                         median_seconds={k:median(r["seconds"] for r in s) for k,s in samples.items()}),immutable=True)
    measured=read(path)
    if measured["run"]!=run or measured["order"]!=schedules or set(measured["samples"])!=set(arms):
        raise ValueError("Changed interleaved deployment timing")
    for k in arms:
        s=measured["samples"][k]
        times=[r["seconds"] for r in s]
        if ([(r["id"],r["seed"]) for r in s]!=[(r["id"],r["seed"]) for r in cohort[3:]]
                or not np.isfinite(times).all() or min(times)<=0 or median(times)!=measured["median_seconds"][k]):
            raise ValueError("Invalid deployed latency samples")


def execute(rows, labels, spec, designs):
    role_to_arm, weights = freeze(spec,designs)
    arms = list(weights)
    schedule = orders(rows,arms+["capture"],"generation")
    record(OUT/"generation_order.json",schedule,immutable=True)
    exclusive()
    if "5090" not in torch.cuda.get_device_name() or torch.cuda.get_device_capability()!=(12,0):
        raise ValueError("Requires RTX 5090 SM120")
    torch.set_num_threads(4)
    archive = complete_references(rows)
    cache = encode_manifest("pixart",rows,encoder_override=str(T5))
    settings = dict(matmul_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32)
    native = read(CONFIG)
    record(OUT/"execution.json",dict(protocol_sha256=digest(OUT/"protocol.json"),
           selection_sha256=digest(OUT/"selection.json"),implementation_sha256=digest(OUT/"implementation.json"),
           source=digest(CONFIG),state=native["state_fingerprint"],gpu=torch.cuda.get_device_name(),numeric=settings,
           weights={k:sha_tensor(w) for k,w in weights.items()},generation_order_sha256=digest(OUT/"generation_order.json"),
           reference_archive_sha256=archive,ordered_reference_sha256=objhash([digest(Path(r["reference_image"])) for r in rows]),
           ordered_embedding_sha256=objhash([digest(cache/(encoder_cache_key(r)+".pt")) for r in rows])),immutable=True)
    run = digest(OUT/"execution.json")
    pipe=load_pipeline("pixart")
    replace_layers(pipe.transformer,STATE,"native")
    pipe.transformer.eval().requires_grad_(False)
    pipe.vae.eval().requires_grad_(False)
    if not torch.equal(canonical_up(pipe),weights["svd32"]):
        raise ValueError("Installed native original differs from both fits")
    ctrl={k:InstalledUp(pipe,weights["svd32"],w) for k,w in weights.items() if k!="svd32"}
    ev=ImageEvaluator(device="cuda",batch_size=8)
    proof=OUT/"equivalence.json"
    expected=dict(run=run,checked={k:[r["id"] for r in rows[:2]] for k in ctrl},
                  exact=["native_FF","terminal_latent","decoded","RGB"])
    if not proof.exists():
        for k,device in ctrl.items():
            for row in rows[:2]:
                exact_render(device,row,dict(logical_up=weights[k]),ev)
        record(proof,expected,immutable=True)
    elif read(proof)!=expected:
        raise ValueError("Changed equivalence proof")
    render(pipe,ctrl,weights,rows,schedule,run,ev)
    score(rows,labels,role_to_arm,weights,schedule,run,ev,spec["scoring"])
    benchmark(pipe,ctrl,arms,rows,run)
    record(OUT/"completion.json",dict(run=run,status="measured",n=len(rows),role_to_arm=role_to_arm,
           unique_arms=len(arms),ordinary_images=len(rows)*len(arms),paired_images=len(rows)*len(arms),
           protocol_sha256=digest(OUT/"protocol.json"),selection_sha256=digest(OUT/"selection.json"),
           fid_sha256=digest(OUT/"fid.json"),latency_sha256=digest(OUT/"latency.json"),
           equivalence_sha256=digest(proof)),immutable=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare",action="store_true")
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/".lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows,labels,spec=register()
        designs=bind(spec)
        if args.prepare:
            print("Bound both fit designs and implementation",OUT/"implementation.json")
        else:
            execute(rows,labels,spec,designs)
