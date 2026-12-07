"""Show actual native K/V query locations and FIDs on the common 100 PixArt prompts."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np

import pixart_physical_line_search as line
from pixart_last_step_paired2000 import groups, paired_estimates
from search_fid_features import fid_terms

parent, poll, fd = line.parent, line.poll, line.fd
OUT = parent.OUT.parent / "trajectory_query_map_v1"
FEATURES = ("matched100", "training2500")


def observations(spec, rows):
    catalog, matched, refsha, _, peers, observed = line.add_prior_banks("search",spec,rows,line.embedding_receipt(rows))
    previous = line.read(parent.OUT/"search/selection.json")
    secants = line.read(fd.OUT/"search/selection.json")
    real = line.data.training_reference(rows)
    points = {}
    for receipt, arms in [(previous, list(previous["points"])), (secants,["secant_0","secant_1"]), (observed,[poll.POLL])]:
        for a in arms:
            signature = receipt["physical"][a]
            matrix, directory, source, archive = catalog[signature]
            score = {k:fid_terms(matrix, r)["fid"] for k,r in zip(FEATURES,(matched,real),strict=True)}
            if abs(receipt["scores"][a]["fid"] - score["matched100"]) > 1e-7:
                raise ValueError("Canonical matched FID changed")
            points[a] = dict(gains=receipt["points"][a], physical=signature, scores=score,
                             source=str((directory/"features"/(source+".npz")).relative_to(parent.ROOT)),
                             feature_sha256=archive)
    if len({value["physical"] for value in points.values()}) != 9:
        raise ValueError("Expected nine distinct physical configurations")
    intervals = {}
    for a in (parent.CENTER,parent.BASE,previous["winners"]["full"],secants["winner"]):
        candidate = catalog[points[poll.POLL]["physical"]][0]
        control = catalog[points[a]["physical"]][0]
        intervals[a] = paired_estimates(candidate,control,matched,groups(rows))
    return dict(n=len(rows),manifest=spec["panels"]["search"]["manifest"],reference_sha256=refsha,
                real2500=line.data.array_sha(real),peers=peers,poll_selection=line.digest(poll.OUT/"search/selection.json"),
                points=points,poll_minus_controls=intervals,
                selection_scope="All reported metrics reuse the search prompts. The poll arm itself was selected on disjoint FID40 before this panel, and the other optimizers selected their winners on FID100.")


def render(result):
    points=result["points"]
    families={"SVD32":("o",[parent.BASE]),"Center":("s",[parent.CENTER]),
              "Full STE":("^",["full_0","full_1"]),"Terminal STE":("v",["terminal_0","terminal_1"]),
              "Physical gradient":("D",["secant_0","secant_1"]),"Measured endpoint":("*",[poll.POLL])}
    center = points[parent.CENTER]["scores"]
    deltas = [v["scores"][k]-center[k] for v in points.values() for k in FEATURES]
    limit = max(abs(np.asarray(deltas)))
    norm=TwoSlopeNorm(vcenter=0, vmin=-limit, vmax=limit)
    fig,axes=plt.subplots(1,2,figsize=(10,4.8),layout="constrained",sharex=True,sharey=True)
    for ax,k,title in zip(axes,FEATURES,("100 matched references","2,500 fixed training references"),strict=True):
        for _,(marker,arms) in families.items():
            xy=np.array([points[a]["gains"] for a in arms])
            scat=ax.scatter(xy[:,0],xy[:,1],c=[points[a]["scores"][k]-center[k] for a in arms],
                            cmap="RdBu_r",norm=norm,s=180 if marker=="*" else 90,marker=marker,
                            edgecolors="#2f3940",linewidths=.7,zorder=3)
        ax.set(xlabel="K correction gain",xlim=(-.06,1.06),ylim=(-.05,.57),title=title)
        ax.set_xticks([0,.25,.5,.75,1]); ax.set_yticks([0,.125,.25,.375,.5])
        ax.grid(alpha=.19);ax.set_axisbelow(True)
    axes[0].set_ylabel("V correction gain")
    fig.colorbar(scat,ax=axes,label="FID change from center")
    legend=[Line2D([],[],marker=m,ls="",markeredgecolor="#2f3940",markerfacecolor="#d3dbe2",label=f)
            for f,(m,_) in families.items()]
    axes[0].legend(handles=legend,loc="lower right",fontsize=8)
    fig.suptitle("PixArt-Σ native NVFP4  ·  100 generated images per physical configuration")
    for ext in ("png","pdf"):
        p=OUT/("query_map."+ext)
        tmp=p.with_suffix(".tmp")
        fig.savefig(tmp,format=ext,dpi=165)
        tmp.replace(p)
    plt.close(fig)


def main():
    spec, panels = line.load()
    r=observations(spec,panels["search"])
    poll.store_result(OUT/"result.json",r)
    render(r)
    p=r["points"]
    lines=["# PixArt 直接 FID 搜索的九个实际权重点", "",
           "九种配置各用相同的 100 条提示词和种子完成固定归约原生生成，共 900 张图。"
           "颜色表示该参考集下相对半幅中心的 ΔFID，点间区域尚未测量。", "",
           "![九个原生查询点](query_map.png)", "",
           "| 原生权重 | K | V | 匹配 100 参考 FID | 固定 2500 参考 FID |",
           "| --- | ---: | ---: | ---: | ---: |"]
    for name,pt in p.items():
        k,v=pt["gains"]
        lines.append(f"| {name} | {k:.4f} | {v:.4f} | {pt['scores']['matched100']:.4f} | {pt['scores']['training2500']:.4f} |")
    lines+=["","| V=0.375 物理端点减去对照 | 匹配 ΔFID100 | 十组配对删除近似 95% 区间 |",
            "| --- | ---: | ---: |"]
    for a,c in r["poll_minus_controls"].items():
        lo,hi=c["intervals"]["fid"]["approximate_t95"]
        lines.append(f"| {a} | {c['full']['delta']['fid']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    lines+=["","物理端点在独立的 40 张训练图上选出，完整轨迹和物理梯度的步长使用表中 100 条提示词选择。"
            "区间反映固定种子下提示词与参考组成的敏感性，未校正多次比较。", "",
            "[分数、配对估计和来源](result.json) · [矢量图](query_map.pdf)"]
    (OUT/"README.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
