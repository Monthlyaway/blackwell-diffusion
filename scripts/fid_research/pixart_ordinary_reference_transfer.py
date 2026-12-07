"""Post-hoc CPU comparison of ordinary and fixed-reduction PixArt FID using two real populations."""
from collections import Counter
import json
import os
from pathlib import Path

if __name__=="__main__":
    for variable in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","BLIS_NUM_THREADS"):
        os.environ[variable]="2"

import numpy as np
from scipy.stats import t
import torch

from atomic_metadata import atomic_write_text
import pixart_search_reference_choice as choice
from pixart_large_real_fit import CACHE, REAL
from search_fid_features import digest, fid_terms

ROOT = choice.parent.ROOT
OUT = choice.parent.OUT.parent/"trajectory_gain_ordinary_reference_v1"
CONTROLS = (choice.BASE, choice.CENTER, "terminal")
TERMS = ("fid", "mean_squared_distance", "covariance_distance")


def close(a, b):
    if not np.isfinite([a,b]).all() or abs(a-b) > 1e-7:
        raise ArithmeticError(f"Inconsistent empirical FID terms: {a} vs {b}")


def difference(a, b):
    value = {k:a[k]-b[k] for k in TERMS}
    close(value["fid"], value["mean_squared_distance"]+value["covariance_distance"])
    return value


def scores(banks, matched, fixed, ids):
    matched = matched[ids]
    generated = {arm:x[ids] for arm,x in banks.items()}
    panel = {name:{arm:fid_terms(x,ref) for arm,x in generated.items()}
             for name,ref in (("matched",matched),("fixed2500",fixed))}
    delta = {name:{k:difference(arms["full"],arms[k]) for k in CONTROLS} for name,arms in panel.items()}
    delta["interaction"] = {k:difference(delta["fixed2500"][k],delta["matched"][k]) for k in CONTROLS}
    mu_change = fixed.mean(0,dtype=np.float64)-matched.mean(0,dtype=np.float64)
    mu_full = generated["full"].mean(0,dtype=np.float64)
    for k in CONTROLS:
        close(delta["interaction"][k]["mean_squared_distance"],
              -2*np.vdot(mu_full-generated[k].mean(0,dtype=np.float64),mu_change))
    return dict(scores=panel,delta=delta)


def sensitivity(full, deleted):
    def interval(center, values):
        a = np.asarray(values)
        se = float(np.sqrt(.9*np.square(a-a.mean()).sum()))
        width = t.ppf(.975,9)*se
        return dict(delete_group_se=se,approximate_t95=[float(center-width),float(center+width)])
    return {ref:{ctrl:{k:interval(center,[x["delta"][ref][ctrl][k] for x in deleted]) for k,center in val.items()}
                 for ctrl,val in controls.items()} for ref,controls in full["delta"].items()}


def evidence(path):
    return dict(path=str(path.relative_to(ROOT)),sha256=digest(path))


def stage_result(stage, spec, rows, fixed, search, historical):
    folder = choice.parent.OUT/stage
    names = {"full":search["winners"]["full"], "terminal":search["winners"]["terminal"],
             choice.BASE:choice.BASE, choice.CENTER:choice.CENTER}
    banks, measured, _, path = choice.fd.verified_peer(stage,spec,rows,choice.embedding_receipt(rows))
    receipt = choice.read(path)
    run = choice.read(folder/"execution.json")
    if (receipt["run"]!=digest(folder/"execution.json") or len(rows)!={"search":100,"confirm":400}[stage]
            or run["deterministic_reduction"]!=(stage=="search") or run["physical"]!=search["physical"]
            or len({search["physical"][name] for name in names.values()})!=len(names)):
        raise ValueError("Unexpected native weights, reduction, sample count or execution")
    values = {role:banks[name] for role,name in names.items()}
    real = banks["reference"]
    full = scores(values,real,fixed,slice(None))
    for role,name in names.items():
        for k,v in full["scores"]["matched"][role].items():
            close(v,receipt["scores"][name][k])
    result = dict(n=len(rows),roles=names,physical={r:search["physical"][name] for r,name in names.items()},
                  gains={r:search["points"][name] for r,name in names.items()},execution=evidence(folder/"execution.json"),
                  source=evidence(path),manifest=evidence(choice.parent.OUT/(stage+".json")),full=full,
                  archives={r:dict(path=str((folder/"features"/(name+".npz")).relative_to(ROOT)),
                                   sha256=measured["feature_sha256"][name]) for r,name in dict(names,reference="reference").items()})
    if stage=="search":
        if (historical["selection_sha256"]!=digest(path) or historical["generated_archives"]!=measured["feature_sha256"]
                or historical["reference_features_sha256"]["matched100"]!=choice.array_sha(real)):
            raise ValueError("Changed historical FID100 reference-transfer banks")
        six = choice.read(choice.OUT/"selection.json")
        if six["parent"]!=digest(path) or six["feature_sha256"]!=measured["feature_sha256"] or six["reference_features_sha256"]!=historical["reference_features_sha256"]:
            raise ValueError("Six-arm reference-choice report differs from the archived training features")
        result["historical_six_arm_search"] = evidence(choice.OUT/"selection.json")
        for role,name in names.items():
            for key,old in (("matched","matched100"),("fixed2500","training2500")):
                for term,v in full["scores"][key][role].items():
                    close(v,six["scores"][old][name][term])
                if name in historical["scores"][old]:
                    close(full["scores"][key][role]["fid"],historical["scores"][old][name])
        return result
    if (receipt["status"]!="measured" or any(receipt["roles"][k]!=name for k,name in names.items())
            or receipt["selection"]!=historical["selection_sha256"]):
        raise ValueError("Mismatched ordinary FID400 deployment")
    labels = choice.groups(rows)
    for group in range(10):
        counts = Counter(r["category"] for r,g in zip(rows,labels,strict=True) if g==group)
        if len(counts)!=10 or set(counts.values())!={4}:
            raise ValueError("Expected four ordinary prompts per category and deletion group")
    deleted = [scores(values,real,fixed,labels!=g) for g in range(10)]
    intervals = sensitivity(full,deleted)
    for ctrl in CONTROLS:
        original = receipt["contrasts"]["full_minus_"+ctrl]
        for k in TERMS:
            for i,s in enumerate(deleted):
                close(s["delta"]["matched"][ctrl][k],original["leave_group_out"][i]["delta"][k])
            for a,b in zip(intervals["matched"][ctrl][k]["approximate_t95"],
                           original["intervals"][k]["approximate_t95"],strict=True):
                close(a,b)
    return dict(result,deleted=deleted,group_indices=labels.tolist(),group_sha256=choice.objhash(labels.tolist()),
                intervals=intervals)


def markdown(result):
    stages = result["stages"]
    names = {choice.BASE:"SVD32",choice.CENTER:"网格中心","terminal":"终步梯度"}
    lines = ["# PixArt 全轨迹 FID 梯度在两种真实参考集上的表现", "",
             "事后分析复用了 FID100 选出的全轨迹权重 `full_0` 和终步权重 `terminal_0`。"
             "每个单元都以同一批生成特征计算经验 FID。配对参考取各提示词对应的真实图；固定参考取梯度训练所用、"
             "与这些提示词分离的 2,500 张真实图。ΔFID 为全轨迹减对照，负数表示全轨迹权重的点估计更低。", "",
             "| 生成面板 | 对照 | 配对参考 ΔFID | 固定参考 ΔFID | 参考交互（固定减配对） |",
             "| --- | --- | ---: | ---: | ---: |"]
    for stage,title in (("search","100 · 固定归约搜索"),("confirm","400 · 普通推理")):
        for ctrl,name in names.items():
            d = stages[stage]["full"]["delta"]
            lines.append(f"| {title} | {name} | {d['matched'][ctrl]['fid']:+.4f} | "
                         f"{d['fixed2500'][ctrl]['fid']:+.4f} | {d['interaction'][ctrl]['fid']:+.4f} |")
    lines += ["", "## 独立普通推理的配对删组结果", "",
              "十个组各含 40 条提示词、每类 4 条。每次同时删去各生成臂的同一组。"
              "配对参考同步删去 40 张真实图，固定参考始终保留全部 2,500 张。交互先在每个删组样本内相减，"
              "再计算近似 95% 配对删组敏感性区间（t，9 个自由度）。区间条件于固定参考库与本次扩散随机种子。", "",
              "| 对照 | 比较 | ΔFID | 均值项 | 协方差项 | ΔFID 的 95% 敏感性区间 |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    ordinary = stages["confirm"]
    for ctrl,name in names.items():
        for ref,label in (("matched","配对"),("fixed2500","固定 2,500"),("interaction","固定减配对")):
            d = ordinary["full"]["delta"][ref][ctrl]
            lo,hi = ordinary["intervals"][ref][ctrl]["fid"]["approximate_t95"]
            lines.append(f"| {name} | {label} | {d['fid']:+.4f} | {d['mean_squared_distance']:+.4f} | "
                         f"{d['covariance_distance']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    lines += ["", "两种参考条件同时改变了参考图数量和构成。100 图参与步长选择，400 图为独立提示词，"
              "两面板也使用了不同归约方式。新增生成图数为零。", "",
              "[各臂两套完整 FID、均值项、协方差项、十次删组及特征来源](result.json)", ""]
    return "\n".join(lines)


def main():
    torch.set_num_threads(2)
    spec, panels = choice.parent.load()
    search = choice.read(choice.parent.OUT/"search/selection.json")
    old = choice.read(choice.TRANSFER)
    fixed = choice.training_reference(sum(panels.values(),[]))
    signature = choice.array_sha(fixed)
    if (old["reference_features_sha256"]["training2500"]!=signature
            or search["winners"]!=choice.parent.choose(search["points"],search["aliases"],search["scores"])):
        raise ValueError("Training reference or frozen trajectory search winners changed")
    result = dict(post_hoc=True,new_generated_images=0,scorer=spec["scorer"],fixed_n=len(fixed),
                  fixed_reference_array_sha256=signature,fixed_source=evidence(CACHE),fixed_manifest=evidence(REAL/"manifest.json"),
                  diagnostic=evidence(Path(__file__).resolve()),historical_search=evidence(choice.TRANSFER),
                  stages={s:stage_result(s,spec,panels[s],fixed,search,old) for s in ("search","confirm")})
    OUT.mkdir(parents=True,exist_ok=True)
    atomic_write_text(OUT/"result.json",json.dumps(result,indent=2,allow_nan=False)+"\n")
    atomic_write_text(OUT/"README.md",markdown(result))
    print(OUT/"README.md",flush=True)


if __name__=="__main__":
    main()
