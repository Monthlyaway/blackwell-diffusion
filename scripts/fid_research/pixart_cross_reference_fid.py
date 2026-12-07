"""Balanced matched-vs-crossed FID; fixed native PixArt images, CPU only."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.linalg import svdvals

from atomic_metadata import atomic_write_text
from compare_flux_supervisors import read_feature
import pixart_search_reference_choice as choice
from plot_pixart_line import archived
from search_fid_features import digest, fid_terms

ROOT=choice.parent.ROOT
OUT=choice.parent.OUT.parent/"trajectory_gain_search_transfer_v1/pairing"
PLAN="12050b5697874526507ff4f2450fac208ce436df9518b32e855b79f94c3e1c3b"
CANDIDATE,CONTROL="terminal_1","full_0"
ARMS=(CANDIDATE,CONTROL)
METRICS=("fid","mean_squared_distance","covariance_distance")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(x,y):
    if not np.isfinite([x,y]).all() or abs(x-y) > 1e-7:
        raise ArithmeticError(f"FID identity mismatch: {x} vs {y}")


def halves(rows, rep):
    ids=[r["id"] for r in rows]
    categories=Counter(r["category"] for r in rows)
    require(len(set(ids))==len(rows) and len(categories)==10 and set(categories.values())=={len(rows)//10}
            and len(rows)%20==0, "Cannot form two balanced and disjoint halves")
    a,b=[],[]
    for c in sorted(categories):
        def key(i):
            return hashlib.sha256(("pixart-cross-ref-v1"+str(rep)+ids[i]).encode("utf8")).digest(),ids[i]
        order=sorted((i for i,r in enumerate(rows) if r["category"]==c),key=key)
        h=len(order)//2
        a.extend(order[:h])
        b.extend(order[h:])
    return {"A":np.array(sorted(a)), "B":np.array(sorted(b))}


class FeatureGrams:
    """One generated/canonical-real Gram triplet; recenter exactly on each chosen subset."""
    def __init__(self,generated,real):
        x,y=np.asarray(generated,dtype=np.float64),np.asarray(real,dtype=np.float64)
        self.xx=x@x.T
        self.yy=y@y.T
        self.xy=x@y.T

    def terms(self,ix,iy):
        n,m=len(ix),len(iy)
        xx,yy,xy=self.xx[np.ix_(ix,ix)],self.yy[np.ix_(iy,iy)],self.xy[np.ix_(ix,iy)]
        mx,my,c=xx.mean(),yy.mean(),xy.mean()
        mean=mx+my-2*c
        trace=(xx.trace()-n*mx)/(n-1)+(yy.trace()-m*my)/(m-1)
        centered=xy-xy.mean(0)-xy.mean(1)[:,None]+c
        cross=svdvals(centered/np.sqrt((n-1)*(m-1)),check_finite=False).sum()
        cov=trace-2*cross
        return dict(fid=float(mean+cov),mean_squared_distance=float(mean),covariance_distance=float(cov))


def summary(values):
    values=np.asarray(values,dtype=float)
    require(np.isfinite(values).all(),"Nonfinite descriptive values")
    return dict(n=len(values),mean=float(values.mean()),median=float(np.median(values)),
                min=float(values.min()),max=float(values.max()),positive=int((values>0).sum()),
                negative=int((values<0).sum()),zero=int((values==0).sum()))


def contrasts(matrices,real,rows):
    require(real.shape==(len(rows),2048) and all(x.shape==real.shape for x in matrices.values()) and
            set(matrices)==set(ARMS), "Expected the same prompt and feature layout for both native arms and real images")
    grams={a:FeatureGrams(x,real) for a,x in matrices.items()}
    records=[]
    for rep in range(32):
        ix=halves(rows,rep)
        cells={}
        for i in ("A","B"):
            for j in ("A","B"):
                values={a:grams[a].terms(ix[i],ix[j]) for a in ARMS}
                if rep==0:
                    for a,x in matrices.items():
                        direct=fid_terms(x[ix[i]],real[ix[j]])
                        for k in METRICS:
                            close(values[a][k],direct[k])
                cells[i+j]=dict(arms=values,delta={k:values[CANDIDATE][k]-values[CONTROL][k] for k in METRICS})
        d={name:{k:(cells[first]["delta"][k]+cells[second]["delta"][k])/2 for k in METRICS}
           for name,first,second in (("matched","AA","BB"),("crossed","AB","BA"))}
        d["interaction"]={k:d["matched"][k]-d["crossed"][k] for k in METRICS}
        def mu_diff(x):
            return x[ix["A"]].mean(0,dtype=np.float64)-x[ix["B"]].mean(0,dtype=np.float64)
        analytical=-float(np.vdot(mu_diff(matrices[CANDIDATE])-mu_diff(matrices[CONTROL]),mu_diff(real)))
        close(analytical,d["interaction"]["mean_squared_distance"])
        for t in d.values():
            close(t["fid"],t["mean_squared_distance"]+t["covariance_distance"])
        records.append(dict(repetition=rep,half_indices={k:v.tolist() for k,v in ix.items()},cells=cells,
                            **d,analytical_mean_interaction=analytical))
    stats={phase:{k:summary([z[phase][k] for z in records]) for k in METRICS} for phase in ("matched","crossed","interaction")}
    return records,stats


def validate_plan():
    path=OUT/"protocol.json"
    require(digest(path)==PLAN,"Frozen pairing protocol changed")
    plan=choice.read(path)
    parent=choice.parent.OUT/"search/selection.json"
    sel=choice.OUT/"selection.json"
    frozen=choice.read(sel)
    require(digest(parent)==plan["original_parent_selection"] and digest(sel)==plan["origin_selection_sha256"]
            and (plan["candidate"],plan["control"])==ARMS
            and frozen["winners"]=={choice.LARGE:CANDIDATE,choice.MATCHED:CONTROL}
            and {k:frozen["physical"][k] for k in ARMS}==plan["physical"],"Frozen physical candidate/controls changed")
    return plan,frozen


def source(stage,plan,selected):
    spec,panels=choice.parent.load()
    rows=panels[stage]
    expected={"search":100,"confirm":400}[stage]
    require(len(rows)==expected and spec["panels"][stage]["manifest"]==plan["ordinary_panels"][stage],"Changed stage rows")
    selection=choice.parent.OUT/"search/selection.json"
    if stage=="search":
        banks,measured,_,peer=choice.fd.verified_peer(stage,spec,rows,choice.embedding_receipt(rows))
        require(peer==selection and selected["feature_sha256"]==measured["feature_sha256"],"Source search bank changed")
        for arm in ARMS:
            close(measured["scores"][arm]["fid"],selected["scores"][choice.MATCHED][arm]["fid"])
        checks=measured["feature_sha256"]
        meta=dict(source=digest(peer), arms={a:checks[a] for a in ARMS}, real=checks["reference"])
        return rows,{a:banks[a] for a in ARMS},banks["reference"],meta
    # Require actual ordinary completion; replay the producer as a reader. Never generate missing rows.
    done=choice.OUT/"confirm/completion.json"
    require(done.is_file(),"Awaiting the measured reference-choice ordinary400 completion")
    require((OUT/"search.json").is_file() and choice.read(OUT/"search.json")["protocol"]==PLAN,"Missing paired search receipt")
    def frozen(path,obj,immutable=False):
        require(path.is_file() and choice.read(path)==obj,f"Archived measurement changed at {path}")
    with archived(),patch.object(choice,"record",frozen):
        report=choice.confirm(spec,rows,selected)
    require(report["status"]=="measured" and report["n"]==report["real_n"]==400 and
            report["selection"]==plan["origin_selection_sha256"],"Missing independent confirmation provenance")
    root=choice.parent.OUT/"confirm"
    real, _=read_feature(root/"features/reference.npz",rows,report["reference_sha256"],spec["scorer"])
    matrices={}
    archives={}
    for key,arm in ((choice.LARGE,CANDIDATE),(choice.MATCHED,CONTROL)):
        item=report["sources"][key]
        require(item["physical"]==report["physical"][key]==plan["physical"][arm] and report["roles"][key]==arm,
                "Ordinary panel arm differs from predeclared native weights")
        matrices[arm],_=read_feature(ROOT/item["path"],rows,item["sha256"],spec["scorer"])
        close(fid_terms(matrices[arm],real)["fid"],report["scores"][key]["fid"])
        archives[arm]=item["sha256"]
    meta=dict(source=digest(done),search_diagnostic=digest(OUT/"search.json"),arms=archives,real=report["reference_sha256"])
    return rows,matrices,real,meta


def markdown():
    lines=["# 固定同一批真实图，比较配对半组与交叉半组的 FID", "",
           "每个划分都在十个类别内把提示词等分为 A 和 B。配对条件取 FID(Gₐ,Rₐ) 与 FID(Gᵦ,Rᵦ) 的平均，交叉条件取 FID(Gₐ,Rᵦ) 与 FID(Gᵦ,Rₐ) 的平均。"
           "两个条件的真实图、生成图、类别组成和每次计算的样本数完全一致。FID 只使用两组特征的矩；检验的是提示词对应关系是否影响半组间的配置排序。", "",
           "ΔFID 为 `terminal_1` 减 `full_0`，负值有利于 `terminal_1`。交互项定义为配对 ΔFID 减交叉 ΔFID，正值说明配对半组相对有利于 `full_0`。"
           "在计算搜索面板的交互项前、普通 400 图尚未生成时，已登记对普通 400 面板的方向预测：32 个交互项的平均值大于零。", ""]
    for stage,title in (("search","固定归约搜索，100 条提示词"),("confirm","独立普通推理，400 条提示词")):
        path=OUT/(stage+".json")
        lines.extend([f"## {title}",""])
        if not path.is_file():
            lines+=["等待普通 FID400 两个固定物理配置的完整评分回执。",""]
            continue
        r=choice.read(path); s=r["summaries"]
        lines += [f"每个 FID 单元使用 {r['half_n']} 张生成图与 {r['half_n']} 张真实图，每类各 {r['half_n']//10} 张。"
                  f"其中每个配置有 {r['n']} 张实际生成图，本次分析新增生成图数为零。","",
                  "| 32 次划分 | 均值 | 中位数 | 最小值 | 最大值 | 正 / 负 / 零 | 均值项（平均） | 协方差项（平均） |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for tag,label in (("matched","配对 ΔFID"),("crossed","交叉 ΔFID"),("interaction","交互项")):
            t=s[tag]["fid"]
            lines.append(f"| {label} | {t['mean']:+.4f} | {t['median']:+.4f} | {t['min']:+.4f} | {t['max']:+.4f} | "
                         f"{t['positive']} / {t['negative']} / {t['zero']} | {s[tag]['mean_squared_distance']['mean']:+.4f} | "
                         f"{s[tag]['covariance_distance']['mean']:+.4f} |")
        lines+=["",f"同一面板全部 {r['n']} 条合并计算的 ΔFID 为 {r['unpartitioned']['delta']:+.4f}。分半后分别计算 FID 再平均会改变经验矩。"]
        if stage=="confirm":
            lines.append("独立普通面板的平均交互项"+("符合" if r["supports_frozen_positive_mean"] else "未达到")+"预先登记的严格正向条件。")
        lines+=["",f"[32 个划分、四个单元和核验信息]({stage}.json)",""]
    lines+=["32 个划分共享图像，可描述对分组的敏感性；不能把它们当作独立实验。普通推理同时改变面板、每个 FID 的样本量及原生归约方式。"
            "两个面板的交互项之差无法单独归因于其中一个因素。", "",
            "[冻结协议](protocol.json) · [复现代码](../../../../scripts/fid_research/pixart_cross_reference_fid.py)","",
            "```bash","export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=1",
            "export PYTHONPATH=artifacts/software/triton34:src:scripts:scripts/fid_research:vendor/deepcompressor",
            ".venv/bin/python scripts/fid_research/pixart_cross_reference_fid.py search",
            ".venv/bin/python scripts/fid_research/pixart_cross_reference_fid.py confirm","```",""]
    atomic_write_text(OUT/"README.md","\n".join(lines))


def run(stage):
    plan,selection=validate_plan()
    rows,banks,real,provenance=source(stage,plan,selection)
    records,stats=contrasts(banks,real,rows)
    whole={a:fid_terms(x,real)["fid"] for a,x in banks.items()}
    result=dict(stage=stage,n=len(rows),half_n=len(rows)//2,protocol=PLAN,implementation=digest(Path(__file__)),
                source=provenance, row_ids=[r["id"] for r in rows],seed_by_row=[r["seed"] for r in rows],
                physical=plan["physical"],candidate=CANDIDATE,control=CONTROL,
                unpartitioned=dict(scores=whole,delta=whole[CANDIDATE]-whole[CONTROL]),new_images=0,
                partitions=records,summaries=stats)
    if stage=="confirm":
        result["supports_frozen_positive_mean"]=stats["interaction"]["fid"]["mean"]>0
    choice.poll.store_result(OUT/(stage+".json"),result)
    markdown()
    print(stage,{k:v["fid"] for k,v in stats.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("search","confirm"))
    run(parser.parse_args().stage)
