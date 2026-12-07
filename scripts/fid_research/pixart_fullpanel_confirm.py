"""Prospective FID800 and deployed latency for the standalone PixArt FID400 fit."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from audit_next_round_data import lexical
from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import ImageEvaluator, load_manifest
from blackwell_quant.runtime import (ROOT, embedding_provenance, encode_manifest, encoder_cache_key,
                                     load_pipeline, replace_layers)
from confirm_pixart_terminal import policy
from pixart_bias_search import score_precision
from pixart_fullpanel_fit import OUT as FIT
from pixart_last_step_fit import CONFIG, LAYER, STATE, read, sha_tensor
from pixart_last_step_paired2000 import T5, groups, objhash, paired_estimates
from pixart_terminal_packed import capture_packed
import pixart_up_confirm as common
from run_experiments import state_fingerprint
from search_fid_features import cache_features, digest, fid_terms
from search_gains import record

OUT = ROOT/"results/pixart/fullpanel_up_confirm800_v1"
PANELS = ROOT/"results/fid_protocol"
N = 800


def prepare():
    trained = read(FIT/"design.json")["design"]
    source = read(CONFIG)
    registry = read(PANELS/"protocol.json")["panels"]
    panel = PANELS/"verification2000.json"
    all_rows = load_manifest(panel)
    if registry["verification2000"] != dict(n=2000,sha256=digest(panel)):
        raise ValueError("Verification pool changed")
    rows = []
    for cat in sorted({r["category"] for r in all_rows}):
        options = [r for r in all_rows if r["category"]==cat]
        options.sort(key=lambda r:hashlib.sha256(("pixart-fullpanel-confirm800-v1/"+r["id"]).encode()).digest())
        rows.append(options[:80])
    rows = [r for batch in zip(*rows,strict=True) for r in batch]
    ids = {r["id"] for r in rows}
    texts = {lexical(r["prompt"]) for r in rows}
    avoided = []
    for name in ("anchor1000","search400","final5000"):
        file = PANELS/(name+".json")
        if digest(file) != registry[name]["sha256"]:
            raise ValueError(f"Changed reference split {name}")
        avoided.extend(load_manifest(file))
    for name in ("fit","rerank"):
        path=FIT/(name+"_manifest.json")
        if digest(path) != trained[name+"_manifest_sha256"]:
            raise ValueError("Full-panel fitting manifest changed")
        avoided.extend(load_manifest(path))
    for name,expected in read(PANELS/"protocol.json")["excluded_manifest_sha256"].items():
        path=ROOT/"artifacts/data"/(name+".json")
        if digest(path)!=expected:
            raise ValueError("Historical panel changed")
        avoided.extend(load_manifest(path))
    if (len(ids)!=N or len(texts)!=N or sorted(Counter(r["category"] for r in rows).values()) != [80]*10
            or ids & {r["id"] for r in avoided} or texts & {lexical(r["prompt"]) for r in avoided}
            or any(r["split"]!="verification2000" or r["id"]!="mjhq:"+r["filename"] for r in rows)):
        raise ValueError("Independent panel failed count, split or lexical overlap checks")
    if (trained["source_sha256"]!=digest(CONFIG) or trained["native_state_fingerprint"]!=state_fingerprint(STATE)
            or embedding_provenance("pixart")!=source["encoder_provenance"]):
        raise ValueError("Registered native source or encoder differs")
    assets=read(ROOT/"artifacts/data/image_assets.json")["files"][0]
    archive=Path(assets["path"])
    if digest(archive)!=assets["sha256"]:
        raise ValueError("Changed MJHQ archive")
    refs=[]
    with ZipFile(archive) as bundle:
        for r in rows:
            raw=Path(r["reference_image"]).read_bytes()
            if raw!=bundle.read(r["category"]+"/"+r["filename"]+".jpg"):
                raise ValueError("MJHQ reference differs from archive")
            refs.append(hashlib.sha256(raw).hexdigest())
    labels=groups(rows)
    record(OUT/"manifest.json",rows,immutable=True)
    files=("pixart_fullpanel_confirm.py","pixart_fullpanel_fit.py","pixart_up_confirm.py",
           "pixart_terminal_up.py","pixart_terminal_packed.py","pixart_last_step_paired2000.py")
    spec=dict(rows=N,manifest_sha256=digest(OUT/"manifest.json"),verification_pool_sha256=digest(panel),
              fit_design_sha256=digest(FIT/"design.json"),reference_ordered_sha256=objhash(refs),
              native_config_sha256=digest(CONFIG),native_state_fingerprint=source["state_fingerprint"],
              deletion_groups_sha256=objhash(labels.tolist()),encoder=source["encoder_provenance"]["sha256"],
              model_files=trained["deployed_model_files"],scoring=policy(), code={f:digest(Path(__file__).with_name(f)) for f in files},
              gate="Honor predeclared fit minimum and rerank FID160 < original - 1e-6. Otherwise write not_advanced; zero validation GPU cost.",
              primary="Clean FID800 candidate vs SVD32 from same native prefix and terminal FF inputs, one pair per prompt.",
              secondary="Clean FID800 with deployed step-20 up switch in a separately executed ordinary trajectory. "
                        "Native reductions may vary across prefix executions. Ten balanced paired delete-group t(9) intervals.",
              equivalence="For each paired row original suffix must reproduce ordinary RGB. On the first eight rows also "
                          "capture an actual ordinary step-20 switched trajectory, replay its candidate FF and suffix and require equal RGB.",
              latency="Two ordinary 20-step batch-1 arms. 3 paired warmups, 10 paired alternating timed prompts; include "
                      "embedding load, host hook/device up copy at step 20, restore, VAE and PIL. Report median ratios.",
              cost=dict(ordinary_20step_trajectories=2*N+8+2*13,stored_pngs=3*N,retained_large_captures=0,
                        expected_runtime_basis="about 42 minutes for ordinary calls at 1.52s/image, plus suffix replays, "
                        "T5, scoring and I/O"),
              data_use="MJHQ is reused as the dataset. These 800 unique texts are disjoint from fit400, rerank160, "
                       "anchor1000, search400, final5000 and historical calibration/search/test. Source verification2000 "
                       "was registered earlier for bias candidates; earlier non-advancement left the panel unused for them. "
                       "The other 1200 verification prompts and final5000 stay outside this evaluation.",
              promotion="Flag for larger final evaluation if both independent paired and deployed FID800 improve "
                        "and the ordinary candidate median is <=1.05 times SVD32. Report estimates and intervals regardless.")
    path=OUT/"preregistration.json"
    if path.exists():
        if read(path)["design"] != spec:
            raise ValueError("Independent promotion protocol changed")
    else:
        if (FIT/"fit_selection.json").exists() or (FIT/"selection.json").exists():
            raise ValueError("Cannot register after the fit winner is known")
        record(path,dict(registered_utc=datetime.now(timezone.utc).isoformat(),design=spec),immutable=True)
    return rows,labels,spec


def winner():
    fit=read(FIT/"fit_selection.json")
    sel=read(FIT/"selection.json")
    ckpt=FIT/"frozen_up.safetensors"
    if (sel["design_sha256"]!=digest(FIT/"design.json") or sel["checkpoint_sha256"]!=digest(ckpt)
            or sel["fit_selection_sha256"]!=digest(FIT/"fit_selection.json") or any(sel[k]!=v for k,v in fit.items())
            or sel["rerank_count"]!=160 or sel["fit_count"]!=400 or sel["rerank_metric"]!="standalone_FID160"):
        raise ValueError("Full-panel selection provenance differs")
    trials=sel["training"]
    fractions=read(FIT/"design.json")["design"]["fractions"]
    if [x["fraction"] for x in trials]!=fractions or fractions[0]!=0:
        raise ValueError("Incomplete registered FID400 step grid")
    i=min(range(len(trials)),key=lambda j:trials[j]["fid"])
    lower=sel["rerank_fid"] < sel["rerank_baseline_fid"]-1.e-6
    items=load_file(str(ckpt),device="cpu")
    if (not np.isfinite([x["fid"] for x in trials]+[sel["rerank_fid"],sel["rerank_baseline_fid"]]).all()
            or set(items)!={"original_up","logical_up"} or any(x.dtype!=torch.bfloat16 or x.shape!=(1152,32)
                                                               or not torch.isfinite(x).all() for x in items.values())
            or sel["fit_winner_index"]!=i or sel["fraction"]!=fractions[i] or lower!=sel["run_independent"]
            or trials[i]["weight"]!=sha_tensor(items["logical_up"]) or trials[0]["weight"]!=sha_tensor(items["original_up"])
            or (lower and torch.equal(items["logical_up"],items["original_up"]))):
        raise ValueError("Frozen weights or promotion gate mismatch")
    return sel,items


def equivalence(pipe, ctrl, weights, ev, rows, run):
    from pixart_terminal_up import forward
    from pixart_terminal_packed import pilot
    file=OUT/"deployment_equivalence.json"
    if file.exists():
        if read(file)["run"]!=run:
            raise ValueError("Changed equivalence provenance")
        return
    checked=[]
    for r in rows[:8]:
        captured=[]
        def observe(p,model,row,resolution,steps):
            c,image=capture_packed(p,row,steps,resolution)
            captured.append(c)
            return image
        # Call the same deployed hook used for noninstrumented timing. Only the
        # generation call is wrapped to retain this actual candidate trajectory.
        with patch.object(common,"generate_one",observe):
            actual=ctrl.render("ordinary_last_step",r)
        (c,)=captured
        ff,_,latent,decoded,replay,_,_=forward(pipe,c,weights["logical_up"],ev)
        for name,tensor in (("ff",ff),("x0",latent),("decoded",decoded)):
            pilot.exact_tensor(name,tensor,c[name].to(tensor.device))
        if not np.array_equal(np.asarray(actual),np.asarray(replay)):
            raise ValueError("Deployed candidate RGB differs from same-realization physical replay")
        checked.append(r["id"])
    record(file,dict(run=run,checked=checked,exact=["native_FF","terminal_latent","decoded","RGB"]),immutable=True)


def score(rows,labels,run,spec,ev):
    from pixart_up_confirm import ARMS, complete, paths
    if not all(complete(r,run) for r in rows):
        raise ValueError("Incomplete confirmation triples")
    receipt=objhash([digest(paths(r)[1]) for r in rows])
    matrices={}
    with score_precision():
        for arm in (*ARMS,"reference"):
            images=[Path(r["reference_image"]) if arm=="reference" else OUT/arm/(r["filename"]+".png") for r in rows]
            matrices[arm]=cache_features(OUT/"features"/(arm+".npz"),ev,rows,images,spec["scoring"],
                                         dict(run=run,source=arm,ordered_receipts_sha256=receipt))
    real=matrices["reference"]
    contrasts={k:paired_estimates(matrices[k],matrices["original"],real,labels) for k in ARMS[1:]}
    report=dict(n=len(rows),run=run,scores={k:fid_terms(matrices[k],real) for k in ARMS},
                contrasts=contrasts,ordered_receipts_sha256=receipt,
                feature_sha256={k:digest(OUT/"features"/(k+".npz")) for k in matrices})
    record(OUT/"fid.json",report,immutable=True)
    return report


def execute(rows,labels,spec):
    from pixart_terminal_up import pack_up
    sel,weights=winner()
    evidence=dict(preregistration_sha256=digest(OUT/"preregistration.json"),selection_sha256=digest(FIT/"selection.json"),
                  checkpoint_sha256=sel["checkpoint_sha256"])
    if not sel["run_independent"]:
        record(OUT/"completion.json",dict(**evidence,status="not_advanced",rendered_triples=0,
               reason="Frozen FID400 winner did not improve FID160 by more than 1e-6.",
               rerank_fid=sel["rerank_fid"],rerank_original=sel["rerank_baseline_fid"]),immutable=True)
        return
    for name,expected in spec["model_files"].items():
        if digest(ROOT/"artifacts/models/pixart"/name)!=expected:
            raise ValueError("PixArt model source changed")
    exclusive()
    if torch.cuda.get_device_capability()!=(12,0) or "5090" not in torch.cuda.get_device_name():
        raise ValueError("Expected RTX 5090")
    torch.set_num_threads(4)
    cache=encode_manifest("pixart",rows,encoder_override=str(T5))
    path=OUT/"deployed_up.safetensors"
    packed=pack_up(weights["logical_up"]).contiguous()
    if not path.exists():
        tmp=path.with_suffix(".tmp")
        save_file({"proj_up":packed},str(tmp))
        tmp.replace(path)
    if not torch.equal(load_file(str(path),device="cpu")["proj_up"],packed):
        raise ValueError("Deployment export changed")
    record(OUT/"execution.json",dict(**evidence,ordered_embedding_sha256=objhash(
        [digest(cache/(encoder_cache_key(r)+".pt")) for r in rows]),packed_up_sha256=digest(path),
        model="PixArt-Sigma",gpu=torch.cuda.get_device_name(),selected_step=20,deployed_layer=LAYER,
        math_settings=dict(matmul_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32)),
        immutable=True)
    run=digest(OUT/"execution.json")
    pipe=load_pipeline("pixart")
    replace_layers(pipe.transformer,STATE,"native")
    pipe.transformer.eval().requires_grad_(False)
    pipe.vae.eval().requires_grad_(False)
    ctrl=common.InstalledUp(pipe,weights["original_up"],weights["logical_up"])
    ev=ImageEvaluator(device="cuda",batch_size=8)
    with patch.object(common,"OUT",OUT):
        equivalence(pipe,ctrl,weights,ev,rows,run)
        common.render_rows(pipe,ctrl,weights,rows,run,ev)
        quality=score(rows,labels,run,spec,ev)
        if not (OUT/"latency.json").exists():
            common.benchmark(ctrl,rows,run)
    timing=read(OUT/"latency.json")
    if timing["run"]!=run:
        raise ValueError("Invalid deployed timing")
    median=timing["median_seconds"]
    ratio=median["ordinary_last_step"]/median["original"]
    improve=all(quality["scores"][k]["fid"]<quality["scores"]["original"]["fid"] for k in common.ARMS[1:])
    record(OUT/"completion.json",dict(**evidence,status="measured",run=run,rendered_triples=len(rows),
           fid_sha256=digest(OUT/"fid.json"),latency_sha256=digest(OUT/"latency.json"),
           deployment_equivalence_sha256=digest(OUT/"deployment_equivalence.json"),
           candidate_over_svd32_latency=ratio,svd32_over_candidate_speedup=1/ratio,
           eligible_for_larger_final=bool(improve and ratio<=1.05)),immutable=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare",action="store_true")
    a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/".lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        panel=prepare()
        if not a.prepare:
            execute(*panel)
