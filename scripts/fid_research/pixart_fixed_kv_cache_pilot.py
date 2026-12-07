"""Check exact 1024px PixArt FID training images and time request-local static text K/V reuse."""
import argparse
from collections import Counter
from contextlib import nullcontext
from datetime import datetime,timezone
import fcntl
import hashlib
from pathlib import Path
from statistics import median
import time

import numpy as np
from PIL import Image
import torch

import pixart_fixed_kv_cache as cache
import pixart_trajectory_gain as parent
import pixart_gain_finite_difference as fd
from pixart_last_step_fit import read
from pixart_terminal_gradient import digest,record
from single_image_io import atomic_save_png

OUT=parent.OUT.parent/"fixed_kv_cache_pilot_v1"
CENTER=parent.CENTER
ARMS=(CENTER,"v_minus")
MODES=("ordinary","fixed","cached")


def traces(rows):
    cats=sorted(set(r["category"] for r in rows))
    groups=[sorted((r for r in rows if r["category"]==c),
            key=lambda r:hashlib.sha256(("pixart-fixed-kv-cache-pilot/v1/"+r["id"]).encode()).digest()) for c in cats]
    if len(cats)!=10 or any(len(g)!=4 for g in groups):
        raise ValueError("Expected four fit prompts per MJHQ category")
    return [g[0] for g in groups],[g[1] for g in groups[:3]]


def schedule(rows):
    rng=np.random.Generator(np.random.PCG64(2026120720))
    orders=[]
    for _ in range(0,len(rows),3):
        base=rng.permutation(MODES).tolist()
        for shift in range(3):
            orders.append(base[shift:]+base[:shift])
    return orders[:len(rows)]


def source_images(rows,spec):
    receipt=read(fd.OUT/"fit/completion.json")
    ex=read(fd.OUT/"fit/execution.json")
    if (receipt["run"]!=digest(fd.OUT/"fit/execution.json") or not ex["fixed_down"]
            or not ex["reuse_parent_center"] or receipt["fit_manifest"]!=spec["panels"]["fit"]["manifest"]):
        raise ValueError("Original physical PixArt probe receipt changed")
    points={parent.BASE:[0.,0.],CENTER:spec["center"],"v_minus":fd.probes(spec["center"])["v_minus"]}
    weights,aliases,packed=parent.packed_weights(points)
    if any(packed[k]!=receipt["physical"][k] for k in points) or aliases!={k:k for k in points}:
        raise ValueError("Expected original half-K/V and V-minus packed weights")
    folders={CENTER:parent.OUT/"fit","v_minus":fd.OUT/"fit"}
    result={}
    for arm in ARMS:
        label=ex["aliases"].get(arm)
        images=folders[arm]/"images"
        if arm!=CENTER:
            images=images/label
        files=[]
        run=digest(folders[arm]/"execution.json")
        for r in rows:
            p=images/(r["filename"]+".png")
            rr=folders[arm]/"rows"/(r["filename"]+".json")
            meta=read(rr)
            expected=meta["png"] if arm==CENTER else meta["images"][label]
            if (meta["run"],meta["id"],meta["seed"],expected)!=(run,r["id"],r["seed"],digest(p)):
                raise ValueError("Archived full resolution image or receipt differs")
            with Image.open(p) as im:
                if im.mode!="RGB" or im.size!=(1024,1024) or im.format!="PNG":
                    raise ValueError("Expected 1024px RGB PNG")
            files.append(dict(path=str(p.relative_to(parent.ROOT)),png=expected,receipt=digest(rr)))
        result[arm]=files
    return result,packed,weights


def register():
    import inspect
    from diffusers.models.attention import BasicTransformerBlock
    from diffusers.models.attention_processor import AttnProcessor2_0
    from diffusers.models.transformers.pixart_transformer_2d import PixArtTransformer2DModel
    from diffusers.pipelines.pixart_alpha.pipeline_pixart_sigma import PixArtSigmaPipeline
    paths=[Path(inspect.getfile(c)).resolve() for c in (BasicTransformerBlock,AttnProcessor2_0,PixArtTransformer2DModel,PixArtSigmaPipeline)]
    spec=read(parent.OUT/"protocol.json")["spec"]
    rows=read(parent.OUT/"fit.json")
    if digest(parent.OUT/"fit.json")!=spec["panels"]["fit"]["manifest"] or len(rows)!=40:
        raise ValueError("Expected the original FID40 fit panel")
    chosen,warm=traces(rows)
    inputs,packed,weights=source_images(chosen,spec)
    sources=[Path(__file__).resolve(),Path(cache.__file__),Path(parent.__file__),Path(fd.__file__),Path(parent.grid.__file__),
             parent.ROOT/"src/blackwell_quant/runtime.py",parent.ROOT/"src/blackwell_quant/native.py",
             parent.ROOT/"src/blackwell_quant/research/deterministic_down.py"]
    protocol=dict(model="PixArt-Σ",source_sha256={str(p.relative_to(parent.ROOT)):digest(p) for p in sources},
        diffusers_sources={str(p):digest(p) for p in paths},native_checkpoint=digest(parent.CONFIG),
        native_state=read(parent.CONFIG)["state_fingerprint"],base_protocol=digest(parent.OUT/"protocol.json"),
        physical_fit=digest(fd.OUT/"fit/completion.json"),center_execution=digest(parent.OUT/"fit/execution.json"),
        gains={CENTER:spec["center"],"v_minus":fd.probes(spec["center"])["v_minus"]},packed=packed,settings=spec["settings"],
        fit_manifest=digest(parent.OUT/"fit.json"),chosen_ids=[r["id"] for r in chosen],warmup_ids=[r["id"] for r in warm],
        embeddings=parent.objhash([digest(parent.ROOT/"artifacts/embeddings/pixart"/(parent.encoder_cache_key(r)+".pt")) for r in warm+chosen]),
        archives=inputs,order=schedule(warm+chosen),
        validation="Ten prompts, one per fit40 category; two physical weight sets. For each prompt/weight first run fixed-order "
            "uncached to audit all 56 projection inputs bitwise against first step over 20 calls each; verify its returned RGB against "
            "the archived image. Then run with a fresh cache and compare encoded PNG SHA256 and every decoded RGB byte. "
            "Only advance to speed measurement when all 20 audit and cached trajectories pass and call counts match.",
        deployment="Frozen rank32 NVFP4/Blackwell, no gradients, batch1, 20 steps, CFG 4.5, static BF16 captions. "
            "Cache and raw-conditioning guards are discarded after each request or exception. Raw caption/mask identity and exact values "
            "checked every step; weights/version and layouts checked each native projection. The 56-input equality audit is separate.",
        timing="At center compare ordinary unmodified NVFP4, fixed down, and fixed down + K/V cache; 3 warmups per arm then "
            "10 synchronized wall-clock calls per arm on the same ten prompt/seed pairs, rotated randomized arm order. Includes "
            "activate(center), context installation/reset, any actual weight copies, ordinary conditioning transfer, forward, VAE/PIL "
            "and cache guard costs. Persistent model loading and initial control layouts excluded. Primary ratio of median fixed/cached "
            "seconds per image. Report per-call measurements, absolute/extra peak allocated bytes, maximum reserved and retained cache bytes. "
            "No FID or standalone deployment improvement is inferred from the pilot.")
    path=OUT/"protocol.json"
    if path.exists():
        if read(path)["plan"]!=protocol:
            raise ValueError("Frozen static K/V throughput protocol changed")
    else:
        if (OUT/"execution.json").exists():
            raise ValueError("Register before running pilot")
        record(path,dict(utc=datetime.now(timezone.utc).isoformat(),plan=protocol),immutable=True)
    return protocol,chosen,warm,weights


def sample(deploy,control,ctx,mode,arm,row):
    with torch.inference_mode():
        deploy.activate(arm)
        fixed=control.enabled() if mode!="ordinary" else nullcontext()
        with fixed:
            scope=ctx.on(mode) if mode in ("audit","cached") else nullcontext()
            with scope as audit:
                image=deploy.image(arm,row)
    return image,audit


def rgb_equality(img,reference):
    with Image.open(reference) as im:
        ref=np.asarray(im.convert("RGB"))
    a=np.asarray(img)
    if a.shape!=ref.shape or img.mode!="RGB" or a.dtype!=np.uint8 or ref.shape!=(1024,1024,3):
        return dict(exact=False,mode=img.mode,shape=list(a.shape),mismatched_pixels=None,max_abs_channel=None)
    return dict(exact=bool(np.array_equal(a,ref)),mismatched_pixels=int(np.sum(np.any(a!=ref,axis=-1))),
                max_abs_channel=int(np.max(np.abs(a.astype(np.int16)-ref))))


def validate(deploy,ctrl,ctx,plan,rows,run):
    results=[]
    for arm in ARMS:
        for row,source in zip(rows,plan["archives"][arm],strict=True):
            path=OUT/"equivalence"/arm/(row["filename"]+".json")
            png=path.with_suffix(".png")
            if path.exists():
                item=read(path)
                if (item["run"],item["id"],item["source_png"])!=(run,row["id"],source["png"]):
                    raise ValueError("Stale pilot validation row")
                if item.get("cached_png") and digest(png)!=item["cached_png"]:
                    raise ValueError("Changed cached verification image")
            else:
                item=dict(run=run,id=row["id"],seed=row["seed"],category=row["category"],arm=arm,source_png=source["png"],passed=False)
                original=parent.ROOT/source["path"]
                try:
                    uncached,audit=sample(deploy,ctrl,ctx,"audit",arm,row)
                    item.update(input_audit=audit,uncached_rgb=rgb_equality(uncached,original))
                    del uncached
                    safe=(audit["physical_evaluations"]==1120 and audit["first_inputs_compared"]==1064 and
                          audit["hits"]==0 and not any(audit["unequal_projected_inputs"].values()))
                    if safe:
                        image,cached=sample(deploy,ctrl,ctx,"cached",arm,row)
                        png.parent.mkdir(parents=True,exist_ok=True)
                        atomic_save_png(image,png)
                        item.update(cached_png=digest(png),cached_rgb=rgb_equality(image,original),cache=cached)
                        item["passed"]=bool(item["uncached_rgb"]["exact"] and item["cached_png"]==source["png"] and
                                item["cached_rgb"]["exact"] and cached["physical_evaluations"]==56 and
                                cached["hits"]==1064 and cached["steps"]==20)
                    else:
                        item["cache_skipped"]="Mismatch in native projected caption input or counts"
                except cache.CacheContractError as e:
                    item["cache_error"]=str(e)
                record(path,item,immutable=True)
            results.append(item)
    return results


def timed(deploy,ctrl,ctx,rows,plan,run):
    measured={k:[] for k in MODES}
    warmup={k:[] for k in MODES}
    for i,(row,order) in enumerate(zip(rows,plan["order"],strict=True)):
        for mode in order:
            parent.exclusive()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before=torch.cuda.memory_allocated()
            start=time.perf_counter()
            image,cache_info=sample(deploy,ctrl,ctx,mode,CENTER,row)
            torch.cuda.synchronize()
            seconds=time.perf_counter()-start
            peak=torch.cuda.max_memory_allocated()
            if cache_info and (cache_info["physical_evaluations"]!=56 or cache_info["hits"]!=1064):
                raise cache.CacheContractError("Changed projection counts in timing")
            entry=dict(id=row["id"],seed=row["seed"],seconds=seconds,peak_allocated=peak,peak_extra=peak-before,
                       peak_reserved=torch.cuda.max_memory_reserved(),output_cache_bytes=cache_info["retained_output_bytes"] if cache_info else 0,
                       raw_guard_bytes=cache_info["raw_guard_bytes"] if cache_info else 0)
            (warmup if i<3 else measured)[mode].append(entry)
            del image
    med={a:median(s["seconds"] for s in v) for a,v in measured.items()}
    return dict(run=run,seconds=med,ratio_fixed_over_cached=med["fixed"]/med["cached"],ratio_ordinary_over_cached=med["ordinary"]/med["cached"],
                max_bytes={a:{k:max(v[k] for v in entries) for k in ("peak_allocated","peak_extra","peak_reserved","output_cache_bytes","raw_guard_bytes")} for a,entries in measured.items()},
                images_per_minute={a:60/v for a,v in med.items()},warmup=warmup,samples=measured,mode_order=plan["order"])


def run():
    plan,rows,warm,weights=register()
    done=OUT/"completion.json"
    if done.exists():
        summary=read(done)
        if (summary["protocol"]!=digest(OUT/"protocol.json") or summary["run"]!=digest(OUT/"execution.json") or
                summary.get("validation_sha256") and summary["validation_sha256"]!=digest(OUT/"validation.json") or
                summary.get("timing_sha256") and summary["timing_sha256"]!=digest(OUT/"timing.json")):
            raise ValueError("Published throughput pilot receipts changed")
        return
    parent.runtime()
    ex=OUT/"execution.json"
    record(ex,dict(protocol=digest(OUT/"protocol.json"),hardware=torch.cuda.get_device_name(),torch=torch.__version__,
                   max_memory=torch.cuda.get_device_properties(0).total_memory),immutable=True)
    run_sha=digest(ex)
    summary=dict(protocol=digest(OUT/"protocol.json"),run=run_sha,timed_calls=0,matched_validation_images=0,status="initializing")
    try:
        deploy=parent.grid.Deployment(weights,mixed=False)
        ctrl=parent.FixedPixArtDown(deploy.native.transformer)
        ctx=cache.native_cache(deploy.native,ctrl)
        items=validate(deploy,ctrl,ctx,plan,rows,run_sha)
        record(OUT/"validation.json",dict(run=run_sha,n=len(items),rows=items),immutable=True)
        summary.update(validation_sha256=digest(OUT/"validation.json"),matched_validation_images=sum(r["passed"] for r in items))
        if summary["matched_validation_images"]==20:
            clock=OUT/"timing.json"
            if not clock.exists():
                record(clock,timed(deploy,ctrl,ctx,warm+rows,plan,run_sha),immutable=True)
            t=read(clock)
            if t["run"]!=run_sha or any(len(v)!=10 for v in t["samples"].values()) or t["mode_order"]!=plan["order"]:
                raise ValueError("Invalid pilot timing receipt")
            summary.update(status="measured_faster" if t["ratio_fixed_over_cached"]>1 else "measured_no_speedup",
                timed_calls=30,timing_sha256=digest(clock),median_seconds=t["seconds"],fixed_over_cached=t["ratio_fixed_over_cached"],
                images_per_minute=t["images_per_minute"],max_bytes=t["max_bytes"])
        else:
            summary["status"]="validation_failed"
    except (cache.CacheContractError,torch.cuda.OutOfMemoryError) as err:
        summary.update(status="pilot_runtime_failure",error=type(err).__name__+": "+str(err))
    record(done,summary,immutable=True)
    print(summary,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("register","run"))
    stage=p.parse_args().stage
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/".lock").open("a+b") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        register() if stage=="register" else run()
