"""How do frozen generated context rows change actual FID slopes of PixArt's 40 physical K/V probes?"""
import argparse
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np
import torch

from audit_next_round_data import lexical
from compare_flux_supervisors import read_feature
from pixart_fid_cotangent import fid_cotangent
from pixart_last_step_fit import read, sha_tensor
from pixart_last_step_paired2000 import objhash
from pixart_terminal_gradient import record
from pixart_trajectory_metric import training_reference
from search_fid_features import ROOT, digest, fid_terms

BASE = ROOT/"results/pixart"
OUT = BASE/"trajectory_gain_context_v1"
TRAJECTORY = BASE/"trajectory_gain_fid_v1"
PHYSICAL = BASE/"trajectory_gain_finite_difference_v1"
GRID = BASE/"masked_kv_fid_v1"
REAL = ROOT/"results/fid_protocol/real_fit2500"
DESIGN_SHA = "a817c1150775fedcd7e2580c05ec930f1eb34587f05f0b63cc40c0bc966a0f86"
PROBES = ("k_minus","k_plus","v_minus","v_plus")


def array_sha(matrix):
    return sha_tensor(torch.from_numpy(matrix))


def selection(rows, salt):
    groups = []
    for c in sorted({r["category"] for r in rows}):
        ix = [i for i,r in enumerate(rows) if r["category"]==c]
        groups.append(sorted(ix,key=lambda i: (hashlib.sha256((salt+"\0"+rows[i]["id"]).encode()).digest(),rows[i]["id"])))
    return [i for round_robin in zip(*groups,strict=True) for i in round_robin]


def measured_images(folder, rows, run, tags):
    files = []
    hashes = {p:[] for p in tags}
    for r in rows:
        path = folder/"rows"/(r["filename"]+".json")
        receipt = read(path)
        if [receipt[k] for k in ("run","id","seed")] != [run,r["id"],r["seed"]]:
            raise ValueError(f"Stale image receipt at {path}")
        files.append(digest(path))
        for arm in tags:
            actual = digest(folder/"images"/arm/(r["filename"]+".png"))
            if receipt["images"][arm] != actual:
                raise ValueError(f"Physical image changed in {folder}, {r['id']}, {arm}")
            hashes[arm].append(actual)
    return objhash(files),hashes


def checked_feature(path, rows, archive_sha, meta):
    matrix, observed = read_feature(path,rows,archive_sha,meta)
    if (observed != meta or matrix.shape!=(len(rows),2048) or matrix.dtype!=np.float32
            or not np.isfinite(matrix).all()):
        raise ValueError(f"Invalid archived Inception bank {path}")
    return matrix


def register():
    path = OUT/"design.json"
    if digest(path)!=DESIGN_SHA:
        raise ValueError("Context plan changed")
    spec = read(path)
    if any(digest(ROOT/k)!=sha for k,sha in spec["source_sha256"].items()):
        raise ValueError("A preregistered training input has changed")
    context, fit, real = [read(p) for p in (GRID/"search200.json",TRAJECTORY/"fit.json",REAL/"manifest.json")]
    records = context+fit+real
    if ([len(s) for s in (context,fit,real)] != [200,40,2500] or len({r["id"] for r in records})!=len(records)
            or len({lexical(r["prompt"]) for r in records})!=len(records)):
        raise ValueError("Context, fit and real reference must be mutually disjoint")
    order = selection(context,spec["salt"])
    if (order!=spec["ordered_context_indices"] or [context[i]["id"] for i in order]!=spec["ordered_context_ids"]
            or any(len(Counter(context[i]["category"] for i in order[:n]))!=10 or
                   set(Counter(context[i]["category"] for i in order[:n]).values())!={n//10} for n in spec["M"] if n)):
        raise ValueError("Frozen context ordering or category balance changed")
    arm, folder = spec["context_arm"],GRID/"search"
    origin, ex, cfg = read(GRID/"selection.json"),read(folder/"execution.json"),read(GRID/"protocol.json")
    if (origin["n"]!=len(context) or origin["gains"]!=spec["center"] or origin["winner"]!=arm
            or origin["physical_sha256"][arm]!=ex["packed_weights"][arm] or ex["packed_weights"][arm]!=spec["native_physical_sha256"]
            or origin["run"]!=digest(folder/"execution.json") or ex["manifest_sha256"]!=digest(GRID/"search200.json")
            or ex["stage"]!="search" or ex["protocol_sha256"]!=digest(GRID/"protocol.json")):
        raise ValueError("Context bank is not the original half-K/V training winner")
    receipts, hashes = measured_images(folder,context,origin["run"],[arm])
    if receipts!=origin["ordered_receipts_sha256"]:
        raise ValueError("Prior training row receipts changed")
    bank = checked_feature(folder/"features"/(arm+".npz"), context, origin["feature_sha256"][arm],
                           dict(cfg["scorer"],run=origin["run"],source=arm,ordered_receipts_sha256=receipts,image_hashes=hashes[arm]))
    implementation = OUT/"implementation.json"
    if not implementation.exists() and (PHYSICAL/"fit/completion.json").exists():
        raise ValueError("Freeze the analysis implementation before the physical FID40 receipt")
    sources = [Path(__file__), Path(__file__).with_name("pixart_fid_cotangent.py"),
               Path(__file__).with_name("pixart_trajectory_metric.py"), ROOT/"scripts/search_fid_features.py"]
    record(implementation,dict(design=DESIGN_SHA, sources={str(p.resolve().relative_to(ROOT)):digest(p) for p in sources},
           verified_native_center=ex["packed_weights"][arm], verified_context_bank=origin["feature_sha256"][arm]),immutable=True)
    return spec,fit,bank[order]


def physical_banks(spec,rows):
    folder = PHYSICAL/"fit"
    summary, ex = read(folder/"completion.json"),read(folder/"execution.json")
    parent = read(TRAJECTORY/"fit/completion.json")
    trajectory_spec = read(TRAJECTORY/"protocol.json")["spec"]
    if (summary["fit_manifest"]!=digest(TRAJECTORY/"fit.json") or summary["run"]!=digest(folder/"execution.json")
            or ex["impl"]!=digest(PHYSICAL/"implementation.json") or not ex["fixed_down"] or not ex["reuse_parent_center"]
            or ex["physical"]!=summary["physical"] or ex["physical"]["grid_center"]!=spec["native_physical_sha256"]
            or ex["scorer"]!=trajectory_spec["scorer"] or not summary["reused_parent_center"] or parent["n"]!=40):
        raise ValueError("Physical probe or training center provenance changed")
    cr = read(TRAJECTORY/"fit_center_features.json")
    parent_run = digest(TRAJECTORY/"fit/execution.json")
    imgs = []
    for r in rows:
        rece = read(TRAJECTORY/"fit/rows"/(r["filename"]+".json"))
        img_hash = digest(TRAJECTORY/"fit/images"/(r["filename"]+".png"))
        if [rece[k] for k in ("run","id","seed","png")] != [parent_run,r["id"],r["seed"],img_hash]:
            raise ValueError("Changed training-center image")
        imgs.append(img_hash)
    source = dict(trajectory_spec["scorer"],source="fixed-order native PixArt center",protocol=digest(TRAJECTORY/"protocol.json"),
                  gains=spec["center"],image_hashes=imgs)
    if cr["source"]!=source or parent["run"]!=parent_run:
        raise ValueError("Changed FID40 center provenance")
    center = checked_feature(TRAJECTORY/"fit_center_features.npz",rows,cr["archive_sha256"],source)
    if not (array_sha(center)==cr["features_sha256"]==summary["center_features"]==parent["features"]):
        raise ValueError("Center features no longer match actual optimizer")
    arms = [ex["aliases"][p] for p in PROBES]
    receipts, hashes = measured_images(folder,rows,summary["run"],sorted(set(arms)))
    if receipts!=summary["ordered_receipts_sha256"]:
        raise ValueError("Physical endpoint row receipts changed")
    endpoints = {}
    for p,arm in zip(PROBES,arms,strict=True):
        meta = dict(ex["scorer"],run=summary["run"],source=arm,physical_sha256=ex["physical"][arm],
                    ordered_receipts_sha256=receipts,image_hashes=hashes[arm])
        endpoints[p] = checked_feature(folder/"features"/(arm+".npz"),rows,summary["endpoint_archives"][p],meta)
        if array_sha(endpoints[p])!=summary["endpoint_features"][p]:
            raise ValueError(f"Changed physical feature {p}")
    return center,endpoints,summary


def alignment(v,w):
    x,y = np.asarray(v),np.asarray(w)
    norm = np.linalg.norm(x)*np.linalg.norm(y)
    return dict(cosine=float(np.clip(np.dot(x,y)/norm,-1,1)) if norm else None,
                sign_agreement=(np.sign(x)==np.sign(y)).tolist())


def context_scores(context,center,probes,real,h):
    flat_center = np.concatenate((context,center))
    f0,grad = fid_cotangent(flat_center,real)
    score_diff = abs(f0-fid_terms(flat_center,real)["fid"])
    if score_diff>1e-7:
        raise ArithmeticError("Center FID and differentiable FID disagree")
    f = {p:fid_terms(np.concatenate((context,probes[p])),real)["fid"] for p in PROBES}
    d = np.asarray([(f[b]-f[a])/(2*h) for a,b in zip(PROBES[::2],PROBES[1::2],strict=True)])
    active_grad = grad[len(context):]
    projected = np.array([np.vdot(active_grad,probes[b].astype(np.float64)-probes[a])/(2*h)
                          for a,b in zip(PROBES[::2],PROBES[1::2],strict=True)])
    dilution = len(flat_center)/len(center)
    return dict(M=len(context),active_rows=len(center),total_generated_rows=len(flat_center),real_rows=len(real),
                center_fid=f0,center_scalar_check=score_diff,endpoint_fid=f,physical_slope=d.tolist(),
                projected_center_slope=projected.tolist(),projected_minus_physical=(projected-d).tolist(),
                projected_vs_physical=alignment(projected,d),dilution_factor=dilution,rescaled_physical=(d*dilution).tolist(),
                rescaled_projected=(projected*dilution).tolist(),active_center_cotangent_sha256=array_sha(active_grad))


def write_table(output):
    lines = ["# 固定训练图像对 PixArt 物理 FID40 方向的影响","",
             "每行固定 M 张此前训练搜索的半幅模型图像，另外 40 张来自相同训练提示词的实际物理增益扰动。两组使用同一物理中心，已有 200 张训练图采用普通归约，40 张图采用固定顺序归约。全部分数使用同一份 2500 张真实图特征。", "",
             "| 固定 M | 中心 FID | 物理 K 斜率 | 物理 V 斜率 | 与 M=0 余弦 | 余切投影 K | 余切投影 V | 投影与物理余弦 |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    fmt = lambda x: "未定义" if x is None else f"{x:.4f}"
    for t in output["contexts"]:
        vals=[t["center_fid"],*t["physical_slope"],t["physical_vs_zero"]["cosine"],
              *t["projected_center_slope"],t["projected_vs_physical"]["cosine"]]
        lines.append("| "+str(t["M"])+" | "+" | ".join(map(fmt,vals))+" |")
    lines.extend(["", "较大的 M 同时改变了经验均值和协方差，也稀释了 40 张扰动图像的权重。JSON 同时报告按 (M+40)/40 重标度的斜率。未对添加的 M 个提示词重新渲染候选配置，因此这些条件斜率只描述生成侧统计背景对拟合目标的影响。",
                  "", "[预登记和提示词索引](design.json) · [实测端点、斜率及数据哈希](result.json)"])
    from atomic_metadata import atomic_write_text
    atomic_write_text(OUT/"README.md","\n".join(lines)+"\n")


def analyze():
    spec,rows,context = register()
    center,probes,summary = physical_banks(spec,rows)
    real = training_reference(rows+read(GRID/"search200.json"))
    if array_sha(real)!=summary["real_features"]:
        raise ValueError("Changed common real reference")
    results = []
    for m in spec["M"]:
        value = context_scores(context[:m],center,probes,real,spec["h"])
        if m==0:
            if (abs(value["center_fid"]-summary["center_fid"])>1e-7 or
                    any(abs(value["endpoint_fid"][k]-summary["endpoint_fids"][k])>1e-7 for k in PROBES)
                    or not np.allclose(value["physical_slope"],summary["fid_secant"]["components"],atol=1e-7,rtol=0)
                    or not np.allclose(value["projected_center_slope"],summary["projected_feature_secant"]["components"],atol=1e-7,rtol=0)):
                raise ValueError("M=0 fails physical FID40 reproduction")
        base = results[0] if results else value
        value["physical_vs_zero"] = alignment(value["physical_slope"],base["physical_slope"])
        value["projected_vs_zero"] = alignment(value["projected_center_slope"],base["projected_center_slope"])
        results.append(value)
    result = dict(protocol_sha256=DESIGN_SHA, implementation_sha256=digest(OUT/"implementation.json"), code_sha256=digest(Path(__file__)), parent_fit_sha256=digest(TRAJECTORY/"fit/completion.json"),
                  physical_fit_sha256=digest(PHYSICAL/"fit/completion.json"), center_features_sha256=array_sha(center),
                  real_features_sha256=array_sha(real), ordered_context_features_sha256=array_sha(context),
                  endpoint_archives=summary["endpoint_archives"],contexts=results)
    write_table(result)
    record(OUT/"result.json",result,immutable=True)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("register","analyze"))
    if parser.parse_args().stage=="register":
        print("Verified frozen design and context matrix", register()[2].shape)
    else:
        print([(r["M"],r["physical_slope"]) for r in analyze()["contexts"]])
