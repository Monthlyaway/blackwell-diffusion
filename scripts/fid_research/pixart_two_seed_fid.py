"""Replicate two fixed PixArt K/V weights with a second noise seed and select by measured FID80."""
import argparse
from collections import Counter
from contextlib import nullcontext
import fcntl
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import t
import torch

from atomic_metadata import atomic_write_text
from confirm_pixart_terminal import policy
import pixart_pooled_physical_fid as pooled
from pixart_gain_fid_context import array_sha, checked_feature, physical_banks
from pixart_physical_line_search import embedding_receipt
from pixart_last_step_paired2000 import groups, objhash, paired_estimates
from pixart_terminal_gradient import digest, record
from search_fid_features import cache_features, fid_terms

parent,grid,poll,fd,data = pooled.parent,pooled.grid,pooled.poll,pooled.fd,pooled.data
ROOT=parent.ROOT
OUT=parent.OUT.parent/"trajectory_seed_fid_v1"
DESIGN="b2d7145e2833c9e72cb738d697410efe6f6a1b377428d086f12568e61bbb0011"
ARMS=("center","endpoint")
POINTS={"center":[.5,.5],"endpoint":[.5,.375]}
SALT="pixart-fid-second-seed-v1/"
read=parent.read


def require(condition,message):
    if not condition:
        raise ValueError(message)


def proof(path):
    return dict(path=str(path.relative_to(ROOT)),sha256=digest(path))


def alternate_rows(rows):
    fresh=[dict(row,seed=int.from_bytes(hashlib.sha256((SALT+row["id"]).encode()).digest()[:8],"big")%2**31) for row in rows]
    seeds={r["seed"] for r in fresh}
    require(len(seeds)==len(fresh) and not seeds.intersection(r["seed"] for r in rows),"Alternate seed collision")
    return fresh


def delete_groups(rows):
    categories=sorted({r["category"] for r in rows})
    require(len(rows)==len({r["id"] for r in rows})==40 and len(categories)==10,"Expected the registered forty prompts")
    order=[]
    for cat in categories:
        ix=sorted((i for i,r in enumerate(rows) if r["category"]==cat),key=lambda i:rows[i]["id"])
        require(len(ix)==4,"Expected four fit prompts per category")
        order.extend(ix)
    labels=np.empty(40,dtype=int)
    labels[order]=np.arange(40)%10
    return labels


def physical_weights():
    points={parent.BASE:[0.,0.],parent.CENTER:POINTS["center"],"endpoint":POINTS["endpoint"]}
    weights,aliases,hashes=parent.packed_weights(points)
    require(len(set(hashes.values()))==3,"Fixed deployed weights alias")
    weights={parent.BASE:weights[parent.BASE], "center":weights[aliases[parent.CENTER]],"endpoint":weights[aliases["endpoint"]]}
    return weights,dict(center=hashes[parent.CENTER],endpoint=hashes["endpoint"])


def register():
    design=read(OUT/"design.json")
    require(digest(OUT/"design.json")==DESIGN and design["arms"]==POINTS and
            all(digest(ROOT/k)==v for k,v in design["sources"].items()),"Frozen two-seed design or source changed")
    spec,panels=parent.load()
    rows=panels["fit"]
    alternate=alternate_rows(rows)
    labels=delete_groups(rows)
    require(spec["scorer"]==policy() and spec["settings"]==dict(resolution=1024,steps=20,guidance=4.5,batch=1,
            generation_matmul_tf32=False,generation_cudnn_tf32=True),"Original scorer or physical sampler changed")
    original_impl=read(parent.OUT/"implementation.json")
    model_files=read(grid.OUT/"implementation.json")["model_files"]
    native=read(parent.CONFIG)
    require(all(digest(ROOT/"artifacts/models/pixart"/k)==v for k,v in model_files.items()) and
            all(digest(ROOT/"src/blackwell_quant"/k)==v for k,v in native["runtime_sha256"].items()) and
            original_impl["protocol"]==digest(parent.OUT/"protocol.json") and all(digest(ROOT/k)==v for k,v in original_impl["sources"].items()) and
            parent.state_fingerprint(parent.STATE)==original_impl["state"] and digest(parent.CONFIG)==original_impl["native_config"],
            "Parent native source or runtime differs")
    center,probes,source=physical_banks(read(data.OUT/"design.json"),rows)
    original=dict(center=center,endpoint=probes["v_minus"])
    real=data.training_reference(rows+panels["search"]+panels["confirm"])
    real_receipt=read(data.REAL/"real_fit2500.json")
    real_file=ROOT/real_receipt["cache"]
    fit=parent.OUT/"fit"
    fd_fit=fd.OUT/"fit"
    orig=read(fit/"execution.json")
    fd_ex=read(fd_fit/"execution.json")
    hashes=physical_weights()[1]
    registered=read(pooled.OUT/"selection.json")
    priors=dict(center=parent.CENTER,endpoint=pooled.PRIOR)
    require(spec["real2500"]==digest(data.REAL/"real_fit2500.json") and real_receipt["sha256"]==digest(real_file)
            and array_sha(real)==source["real_features"]==registered["real_features"]
            and registered["real_n"]==len(real)==2500,"Changed original real2500 reference")
    require(orig["embeddings"]==fd_ex["embeddings"]==embedding_receipt(rows)==embedding_receipt(alternate)
            and orig["impl"]==fd_ex["parent_impl"]==digest(parent.OUT/"implementation.json") and orig["rows"]==[r["id"] for r in rows]
            and hashes==dict(center=source["physical"][parent.CENTER],endpoint=source["physical"]["v_minus"])
            and all(hashes[a]==registered["physical"][priors[a]] and POINTS[a]==registered["points"][priors[a]] for a in ARMS),
            "Original seed cache, packed physical arms or existing parent fit changed")
    archives={}
    fids={}
    for a,p in priors.items():
        item=registered["sources"][p]["fit"]
        path=parent.OUT/"fit_center_features.npz" if a=="center" else fd_fit/"features"/"v_minus.npz"
        archives[a]=proof(path)
        fids[a]=fid_terms(original[a],real)["fid"]
        expected=source["center_fid"] if a=="center" else source["endpoint_fids"]["v_minus"]
        require(path==ROOT/item["archive"] and archives[a]["sha256"]==item["archive_sha256"] and
                array_sha(original[a])==item["features_sha256"] and abs(fids[a]-expected)<1e-7 and
                abs(fids[a]-registered["scores"][p]["fid40_real2500"])<1e-7,"Original FID40 or image feature changed")
    row_meta=[dict(id=r["id"],filename=r["filename"],seed_original=r["seed"],seed_alternate=s["seed"],group=int(group))
              for r,s,group in zip(rows,alternate,labels,strict=True)]
    scripts=[Path(__file__).resolve(),Path(parent.__file__),Path(grid.__file__),Path(fd.__file__),Path(poll.__file__),
             Path(data.__file__),Path(pooled.__file__),Path(pooled.line.__file__),Path(poll.ev.__file__),
             Path(__file__).with_name("pixart_trajectory_metric.py"),Path(__file__).with_name("pixart_last_step_paired2000.py"),
             ROOT/"scripts/search_fid_features.py",ROOT/"src/blackwell_quant/runtime.py"]
    bind=dict(design_sha256=DESIGN,sources={str(p.relative_to(ROOT)):digest(p) for p in scripts},
              parent_implementation=proof(parent.OUT/"implementation.json"),manifest=proof(parent.OUT/"fit.json"),
              execution=proof(fit/"execution.json"),probe_execution=proof(fd_fit/"execution.json"),original_archives=archives,
              original_fid=fids,real_reference=proof(real_file),real_array_sha256=array_sha(real),points=POINTS,physical=hashes,
              rows=row_meta,settings=spec["settings"],scorer=spec["scorer"],embeddings=orig["embeddings"],
              model_files=model_files,new_image_budget=80)
    marker=OUT/"implementation.json"
    if marker.exists():
        require(read(marker)==bind,"Changed two-seed implementation registration")
    else:
        require(not (OUT/"fit").exists() and not (OUT/"confirmation.json").exists(),"Unregistered generation files")
        record(marker,bind,immutable=True)
    return spec,panels,bind,alternate,original,real


def commit_image(directory,row,arm,run,physical,deploy=None):
    """Atomically publish a PNG and its run/seed/physical receipt together, independently of its paired arm."""
    image_path=directory/"image.png"
    receipt_path=directory/"sample.json"
    ident=dict(run=run,id=row["id"],seed=row["seed"],filename=row["filename"],arm=arm,physical=physical)
    if not directory.exists():
        if deploy is None:
            raise FileNotFoundError(directory)
        directory.parent.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=directory.parent,prefix=".staging-") as tmp:
            staging=Path(tmp)/"observation"
            staging.mkdir()
            deploy.activate(arm)
            image=deploy.image(arm,row)
            require((image.mode,image.size)==("RGB",(1024,1024)),"Unexpected alternate-seed PNG")
            image.save(staging/"image.png",format="PNG")
            record(staging/"sample.json",dict(**ident,png_sha256=digest(staging/"image.png")),immutable=True)
            staging.rename(directory)
    require(read(receipt_path)==dict(**ident,png_sha256=digest(image_path)),"Changed alternate seed image or receipt")
    return image_path,digest(receipt_path)


def alternate_banks(rows,bind,generate):
    root=OUT/"fit"
    ex=root/"execution.json"
    identity=dict(implementation_sha256=digest(OUT/"implementation.json"),design_sha256=DESIGN,
                  alternate_manifest_sha256=objhash(rows),embeddings=bind["embeddings"],physical=bind["physical"],
                  reduction="fixed",scorer=bind["scorer"],settings=bind["settings"],row_order="two-seed/fit")
    if not ex.exists():
        require(generate and (not root.exists() or not any(root.iterdir())),"Missing run identity for existing observations")
        record(ex,identity,immutable=True)
    require(read(ex)==identity,"Changed alternate-seed run identity")
    run=digest(ex)
    order=grid.orders(rows,list(ARMS),identity["row_order"])
    def path(row,arm):
        return root/"observations"/arm/row["filename"]
    missing=any(not path(row,a).exists() for row in rows for a in ARMS)
    feature_files={a:root/"features"/(a+".npz") for a in ARMS}
    need_features=any(not p.is_file() for p in feature_files.values())
    deploy=None
    if generate and (missing or need_features):
        parent.runtime()
    if generate and missing:
        weights,physical=physical_weights()
        require(physical==bind["physical"],"Alternate deployed weights differ")
        deploy=grid.Deployment(weights,mixed=False)
    paths={a:[] for a in ARMS}
    receipts={a:[] for a in ARMS}
    control=parent.FixedPixArtDown(deploy.native.transformer) if deploy is not None else None
    validated=read(fd.OUT/"fit/completion.json")["native_validation"]
    layout={k:v for k,v in validated.items() if k not in ("native_vs_fp64","triton_vs_fp64")}
    witness=root/"fixed_down.json"
    if control is not None:
        require(all(control.validation[k]==v for k,v in layout.items()),"Fixed reduction differs from original fit")
        if not witness.exists():
            record(witness,dict(run=run,layout=layout),immutable=True)
    require(read(witness)==dict(run=run,layout=layout),"Missing or changed fixed-reduction evidence")
    with control.enabled() if control is not None else nullcontext():
        for row in rows:
            for a in order[row["id"]]:
                dest=path(row,a)
                png,sha=commit_image(dest,row,a,run,bind["physical"][a],deploy)
                paths[a].append(png)
                receipts[a].append(sha)
    measured={}
    archives={}
    evaluator=grid.ImageEvaluator(device="cuda",batch_size=8) if generate and need_features else None
    for a,dest in feature_files.items():
        meta=dict(run=run,source=a,physical_sha256=bind["physical"][a],ordered_receipts_sha256=objhash(receipts[a]))
        if not dest.exists():
            if evaluator is None:
                raise FileNotFoundError(dest)
            with grid.score_precision():
                cache_features(dest,evaluator,rows,paths[a],bind["scorer"],meta)
        archives[a]=proof(dest)
        measured[a]=checked_feature(dest,rows,archives[a]["sha256"],dict(bind["scorer"],**meta,image_hashes=[digest(p) for p in paths[a]]))
    return measured,archives,{a:objhash(h) for a,h in receipts.items()}


def analyze(original,alternate,real,labels):
    labels=np.asarray(labels)
    require(set(original)==set(alternate)==set(ARMS) and labels.ndim==1 and
            sorted(Counter(labels).items())==[(i,4) for i in range(10)] and
            all(x.shape==(len(labels),real.shape[1]) for x in (*original.values(),*alternate.values())),
            "Invalid two-seed feature rows or deletion groups")
    def scores(keep):
        a={k:v[keep] for k,v in original.items()}
        b={k:v[keep] for k,v in alternate.items()}
        both={k:np.concatenate([a[k],b[k]],axis=0) for k in ARMS}
        return {key:{arm:fid_terms(v,real) for arm,v in bank.items()} for key,bank in
                (("original",a),("alternate",b),("pooled",both))}
    def differences(sc):
        d={k:v["endpoint"]["fid"]-v["center"]["fid"] for k,v in sc.items()}
        d["alternate_minus_original"]=d["alternate"]-d["original"]
        return d
    full=scores(np.ones(len(labels),dtype=bool))
    omitted=[differences(scores(labels!=g)) for g in range(10)]
    delta={}
    for k,v in differences(full).items():
        values=np.array([z[k] for z in omitted])
        se=float(np.sqrt(.9*np.sum((values-values.mean())**2)))
        half=float(t.ppf(.975,9)*se)
        delta[k]=dict(value=v,deleted=values.tolist(),se=se,t95=[v-half,v+half])
    return dict(scores=full,winners={k:min(ARMS,key=lambda arm:full[k][arm]["fid"]) for k in ("original","pooled")},
                delta=delta,alternate_sign_replicated=delta["alternate"]["value"]<0)


def fit(inputs,generate):
    spec,panels,bind,rows,original,real=inputs
    marker=OUT/"fit/selection.json"
    if not generate and not marker.is_file():
        raise FileNotFoundError(marker)
    fresh,archives,hashes=alternate_banks(rows,bind,generate and not marker.exists())
    result=analyze(original,fresh,real,[r["group"] for r in bind["rows"]])
    require(all(abs(result["scores"]["original"][a]["fid"]-bind["original_fid"][a])<1.e-7 for a in ARMS),
            "Two-seed original FIDs disagree with physical source")
    result.update(status="selected",implementation_sha256=digest(OUT/"implementation.json"),
                  execution_sha256=digest(OUT/"fit/execution.json"),design_sha256=DESIGN,
                  real_reference=bind["real_reference"],real_array_sha256=bind["real_array_sha256"],rows=bind["rows"],
                  n_per_seed=len(rows),n_pooled=2*len(rows),new_images=2*len(rows),real_n=len(real),
                  points=POINTS,physical=bind["physical"],selected_physical={k:bind["physical"][a] for k,a in result["winners"].items()},
                  archives=dict(original=bind["original_archives"],alternate=archives),ordered_receipts_sha256=hashes)
    poll.store_result(marker,result)
    return read(marker)


def ordinary(spec,rows,physical):
    """Collect completed GPU sessions via their read-only score, image and timing validators."""
    for source in (parent.OUT,poll.OUT,fd.OUT):
        path=source/"confirm/completion.json"
        if not path.is_file():
            raise FileNotFoundError(path)
    root=poll.OUT/"confirm"
    ex=read(root/"execution.json")
    run=digest(root/"execution.json")
    completion=read(root/"completion.json")
    prior=read(poll.OUT/"search/selection.json")
    emb=embedding_receipt(rows)
    catalog,real,real_sha,controls,peers=poll.ev.peer_banks("confirm",spec,rows,emb)
    old_fit=read(poll.OUT/"fit.json")
    require(prior["fit"]==digest(poll.OUT/"fit.json") and prior["winner"]==poll.query_winner(prior["scores"]) and
            prior["gains"]==prior["points"][prior["winner"]]==POINTS["endpoint"] and
            old_fit["winner_physical"]==prior["selected_physical"]==physical["endpoint"],"Changed prior endpoint selection")
    pts={parent.BASE:[0.,0.],parent.CENTER:spec["center"],poll.POLL:prior["gains"],poll.EXTRAPOLATED:controls[poll.EXTRAPOLATED]}
    _,_,packed=parent.packed_weights(pts)
    expected_physical={a:packed[a] for a in poll.ROLES}
    _,needed=fd.routing(poll.ROLES,expected_physical,catalog)
    common=dict(impl=digest(poll.OUT/"implementation.json"),fit=digest(poll.OUT/"fit.json"),
                manifest=spec["panels"]["confirm"]["manifest"],peers=peers,selection=digest(poll.OUT/"search/selection.json"),
                stage="confirm",points=pts,physical=expected_physical,reference_sha256=real_sha,reduction="ordinary")
    require(ex==dict(**common,embeddings=emb,generated=needed) and all(completion[k]==v for k,v in common.items())
            and completion["run"]==run and completion["status"]=="measured" and completion["n"]==len(rows)==400
            and set(needed)<={poll.POLL} and completion["new_images"]==len(needed)*len(rows),
            "Ordinary endpoint confirmation does not match its frozen search")
    if needed:
        fresh,meta=grid.measure(root,rows,needed,run,spec["scorer"],deployment=None)
        for a in needed:
            catalog[packed[a]]=fresh[a],root,a,meta["feature_sha256"][a]
    banks,archives={},{}
    for role,a in zip(ARMS,(parent.CENTER,poll.POLL),strict=True):
        require(packed[a]==physical[role],"Ordinary weights differ from fit")
        banks[role],folder,label,sha=catalog[packed[a]]
        path=folder/"features"/(label+".npz")
        require(completion["sources"][a]==dict(physical=packed[a],features=str(path.relative_to(ROOT)),feature_sha256=sha)
                and all(abs(v-completion["scores"][a][k])<1e-7 for k,v in fid_terms(banks[role],real).items()),
                "Ordinary endpoint score or archive changed")
        archives[role]=proof(path)
    clock=completion["timing"]
    clock_file=ROOT/clock["path"]
    require(clock_file in [s/"confirm/latency.json" for s in (parent.OUT,fd.OUT,poll.OUT)] and
            clock["session"]==digest(clock_file.parent/"execution.json"),"Unexpected joint timing session")
    if clock_file.parent==root:
        seen={}
        expected={a:seen.setdefault(expected_physical[a],a) for a in poll.ROLES}
        require(clock["arm"]==expected and set(read(clock_file)["samples"])==set(expected.values()),"Changed own timing roles")
    else:
        borrowed=poll.borrowed_clock(clock_file.parent.parent,rows,expected_physical)
        require(borrowed is not None and borrowed["arm"]==clock["arm"] and borrowed["sha256"]==clock["sha256"],
                "Changed inherited timing roles")
    timing=pooled.covered_clock(rows,physical,clock,expected_physical)
    require(timing is not None,"Both checkpoints require one measured ordinary timing session")
    contrasts=paired_estimates(banks["endpoint"],banks["center"],real,groups(rows))
    refpath=parent.OUT/"confirm/features/reference.npz"
    require(digest(refpath)==real_sha and all(
        abs(v-completion["contrasts"][parent.CENTER]["full"]["delta"][k])<1.e-7 for k,v in contrasts["full"]["delta"].items()),
        "Ordinary FID contrast or reference changed")
    return dict(scores={k:fid_terms(v,real) for k,v in banks.items()},reference=proof(refpath),
                endpoint_minus_center=contrasts,archives=archives,timing=timing,
                parents={k:proof(s/"confirm/completion.json") for k,s in (("trajectory",parent.OUT),("endpoint",poll.OUT),("fd",fd.OUT))})


def evaluate(inputs,chosen):
    spec,panels,bind,*_=inputs
    actual=ordinary(spec,panels["confirm"],bind["physical"])
    comparisons={}
    for name,a in chosen["winners"].items():
        picked=actual["endpoint_minus_center"] if a=="endpoint" else None
        comparisons[name]=dict(arm=a,physical=bind["physical"][a],fid=actual["scores"][a]["fid"],
            median_seconds=actual["timing"]["seconds"][a],delta_vs_center=picked["full"]["delta"]["fid"] if picked else 0.,
            paired_t95=picked["intervals"]["fid"]["approximate_t95"] if picked else [0.,0.])
    result=dict(status="measured",n=400,new_images=0,new_timing_calls=0,selection=proof(OUT/"fit/selection.json"),
                manifest=spec["panels"]["confirm"]["manifest"],physical=bind["physical"],choices=comparisons,**actual)
    poll.store_result(OUT/"confirmation.json",result)
    return read(OUT/"confirmation.json")


def markdown(chosen,ordinary_result=None):
    lines=["# PixArt-Σ 两个初始噪声种子下的 FID 选参","",
        "固定 40 个训练提示词和两组已登记的原生 NVFP4 权重。复用第一组种子的图像，第二组种子补测 80 张。"
        "各配置按种子顺序合并 80 个生成特征，选择相对同一组独立 2,500 张真实图像的最低经验 FID。","",
        "| 种子 | 中心 FID | 端点 FID | 端点减中心 | 配对 95% 区间 |","| --- | ---: | ---: | ---: | --- |"]
    for k,label in (("original","原始 40"),("alternate","第二种子 40"),("pooled","合并 80")):
        f=chosen["scores"][k]; d=chosen["delta"][k]; lo,hi=d["t95"]
        lines.append(f"| {label} | {f['center']['fid']:.4f} | {f['endpoint']['fid']:.4f} | {d['value']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    shift=chosen["delta"]["alternate_minus_original"]
    replica="复现" if chosen["alternate_sign_replicated"] else "未复现"
    lines+=["",f"第二种子{replica}原始端点优于中心的方向。种子间 ΔFID 变化为 {shift['value']:+.4f}，"
        f"配对区间 [{shift['t95'][0]:+.4f}, {shift['t95'][1]:+.4f}]。"
        f"原始 FID40 选中 {chosen['winners']['original']}，合并 FID80 选中 {chosen['winners']['pooled']}。","",
        "区间使用十个各含四条提示词的删除组，两个种子同时删除同一提示词，真实参考保持固定。"
        "原始端点已通过第一组种子的搜索筛选。第二种子的符号检验只涉及这批固定提示词。",""]
    if ordinary_result is not None:
        lines+=["## 独立普通推理 FID400","",
                "| 选择依据 | 入选配置 | FID400 | 相对中心 ΔFID（配对区间） | 中位时延（秒） |",
                "| --- | --- | ---: | --- | ---: |"]
        for k,v in ordinary_result["choices"].items():
            lines.append(f"| {k} | {v['arm']} | {v['fid']:.4f} | {v['delta_vs_center']:+.4f} "
                         f"[{v['paired_t95'][0]:+.4f}, {v['paired_t95'][1]:+.4f}] | {v['median_seconds']:.3f} |")
        lines+=["","[普通推理验证与联合时延来源](confirmation.json)",""]
    lines+=["[冻结设计](design.json) · [两种子逐组结果和特征来源](fit/selection.json) · "
            "[复现代码](../../../scripts/fid_research/pixart_two_seed_fid.py)",""]
    atomic_write_text(OUT/"README.md","\n".join(lines))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("register","fit","evaluate","verify"))
    stage=parser.parse_args().stage
    torch.set_num_threads(2)
    with (OUT/".lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if stage!="register" and not (OUT/"implementation.json").is_file():
            raise FileNotFoundError(OUT/"implementation.json")
        inputs=register()
        if stage=="register":
            print("Registered",digest(OUT/"implementation.json"),flush=True)
            return
        if stage=="verify" and not (OUT/"confirmation.json").exists():
            raise FileNotFoundError(OUT/"confirmation.json")
        chosen=fit(inputs,generate=stage=="fit")
        actual=evaluate(inputs,chosen) if stage in ("evaluate","verify") else None
        if stage!="verify" and (actual is not None or not (OUT/"confirmation.json").exists()):
            markdown(chosen,actual)
        print(chosen["winners"],chosen["delta"]["alternate"]["value"],flush=True)


if __name__=="__main__":
    main()
