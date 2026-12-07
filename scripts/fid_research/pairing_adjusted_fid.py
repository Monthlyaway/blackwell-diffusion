"""Historical selection by empirical FID corrected using matched and crossed half-panels."""
from collections import Counter, defaultdict
import hashlib
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np
import scipy

from atomic_metadata import atomic_write_text
from pixart_cross_reference_fid import FeatureGrams, METRICS
import selector_rank_audit as rank
from selector_local_bures import row_hash as ordered_id_hash

OUT = rank.ROOT / "results/reports/pairing_adjusted_fid"
DESIGN = "c1933a1bf4ad7201e19343f6eb6150760d7e52b97d82913b2405c168066777d3"
SALT = "pairing-adjusted-fid-v1"
QUERY, TARGET, PARTS = 128, 2499, 8
POLICIES = ("matched", "adjusted")
AUDIT_DRAWS = (0, 31, 63)


def close(a, b):
    error = abs(a-b)
    if not np.isfinite(error) or error > 1.e-7:
        raise ArithmeticError(f"Independent FID computations differ: {a} and {b}")
    return error


def halves(rows, indices, part):
    """Assign floor/ceil within category. Split odd leftovers equally using independent category hashes."""
    categories = defaultdict(list)
    for i in indices:
        categories[rows[i]["category"]].append(int(i))
    def key(kind, value):
        return hashlib.sha256(f"{SALT}|{part}|{kind}|{value}".encode()).digest(), value
    odd = sorted((c for c,ix in categories.items() if len(ix)%2), key=lambda c:key("category",c))
    extra = set(odd[:len(odd)//2])
    a, b = [], []
    for cat, ix in categories.items():
        ix.sort(key=lambda i:key("id",rows[i]["id"]))
        cut = len(ix)//2 + (cat in extra)
        a.extend(ix[:cut])
        b.extend(ix[cut:])
    if len(a) != len(b) or len(a)+len(b) != len(indices) or set(a)&set(b) or set(a+b) != set(indices):
        raise ValueError("Half-panels must be equal, disjoint and cover all query rows")
    return np.array(sorted(a)), np.array(sorted(b))


def estimate(score, indices, partitions, direct=None):
    full = score(indices, indices)
    cells = []
    for a,b in partitions:
        aa,bb,ab,ba = [score(i,j) for i,j in ((a,a),(b,b),(a,b),(b,a))]
        cells.append({k:dict(matched=(aa[k]+bb[k])/2, crossed=(ab[k]+ba[k])/2) for k in METRICS})
    j = {k:float(np.mean([p[k]["matched"]-p[k]["crossed"] for p in cells])) for k in METRICS}
    scale = (1-QUERY/TARGET)/2
    adjusted = {k:float(full[k]-scale*j[k]) for k in METRICS}
    close(adjusted["fid"], adjusted["covariance_distance"]+adjusted["mean_squared_distance"])
    result = dict(matched={k:full[k] for k in METRICS}, adjusted=adjusted, J=j, partition_scores=cells)
    if direct is not None:
        expected = estimate(direct,indices,partitions)
        errors = {"full":max(close(full[k],expected["matched"][k]) for k in METRICS),
                  "adjusted":max(close(adjusted[k],expected["adjusted"][k]) for k in METRICS)}
        for column in ("matched","crossed"):
            errors[column+"_half"] = max(close(p[k][column],q[k][column]) for p,q in
                zip(cells,expected["partition_scores"],strict=True) for k in METRICS)
        result["direct_max_absolute_error"] = errors
    return result


def summarize(draws, names):
    summary = {}
    for policy in POLICIES:
        winners = Counter(d["winners"][policy] for d in draws)
        regrets = np.array([d["regret"][policy] for d in draws])
        summary[policy] = dict(choices={k:winners[k] for k in names}, oracle_count=int((regrets==0).sum()),
                               mean_regret=float(regrets.mean()))
    change = np.array([d["regret"]["adjusted"]-d["regret"]["matched"] for d in draws])
    summary.update(count=len(draws),changed_winners=sum(d["winners"]["matched"]!=d["winners"]["adjusted"] for d in draws),
                   wins=int((change<0).sum()),losses=int((change>0).sum()),ties=int((change==0).sum()),
                   mean_paired_regret_change=float(change.mean()))
    calibration = {}
    for name in names[1:]:
        by_component = {}
        for metric in METRICS:
            raw = np.array([d["errors_vs_target"][name][metric]["matched"] for d in draws])
            adj = np.array([d["errors_vs_target"][name][metric]["adjusted"] for d in draws])
            by_component[metric] = dict(mean_estimated_bias=float(np.mean(raw-adj)),
                matched=dict(bias=float(raw.mean()),mae=float(np.abs(raw).mean()),rmse=float(np.mean(raw**2)**.5)),
                adjusted=dict(bias=float(adj.mean()),mae=float(np.abs(adj).mean()),rmse=float(np.mean(adj**2)**.5)))
        calibration[name]=by_component
    summary["candidate_minus_baseline_error"] = calibration
    return summary


def replay(model, rows, real, rsha, history):
    rank_path = rank.OUT / (model+"_rank.json")
    original = rank.read(rank_path)
    metadata = rank.HIST/"summary.json"
    if (original["source_sha256"] != rank.digest(Path(rank.__file__)) or original["parent_summary_sha256"] != rank.digest(metadata)
            or original["archive_sha256"]["reference"] != rsha or (history["repetitions"],history["seed"]) != (64,rank.SEED)):
        raise ValueError("Changed historical source, repetitions or seed")
    challenger, baseline = rank.METHODS[model]
    names = [baseline,challenger,rank.EXTRA[model][0]]
    old = {(d["fold"],d["rep"]):d["estimates"] for d in original["draws"] if d["n"]==QUERY}
    if len(old)!=128 or any(list(arms)!=names+["bf16"] for arms in old.values()):
        raise ValueError("Historical candidate order or draw count changed")
    features = {}
    for name in names:
        features[name], sha = rank.source(model+"_"+name,rows)
        if sha != original["archive_sha256"][name]:
            raise ValueError("Historical feature archive changed for "+name)
    folds, draws = [], []
    for fold,(anchor,query,test) in enumerate(rank.split_rows(rows)):
        hashes = {k:ordered_id_hash(rows,ix) for k,ix in (("anchor",anchor),("query",query),("test",test))}
        if hashes != history["split_ids_sha256"][fold] or tuple(map(len,(anchor,query,test)))!=(1499,1000,TARGET):
            raise ValueError("Historical prompt roles changed")
        target = {k:rank.fid_terms(x[test],real[test]) for k,x in features.items()}
        target_error = max(close(t["fid"],original["fold_targets"][fold][k]) for k,t in target.items())
        best = min(names,key=lambda k:target[k]["fid"])
        reference=real[query]
        query_features={k:x[query] for k,x in features.items()}
        query_rows=[rows[i] for i in query]
        grams={k:FeatureGrams(x,reference) for k,x in query_features.items()}
        rng=np.random.default_rng(rank.SEED+fold+100)
        records=[]
        for rep in range(64):
            ix=rng.choice(len(query),max(rank.BUDGETS),replace=False)[:QUERY]
            partitions=[halves(query_rows,ix,p) for p in range(PARTS)]
            scores={}
            for k,x in query_features.items():
                def direct(i,j):
                    return rank.fid_terms(x[i],reference[j])
                scores[k]=estimate(grams[k].terms,ix,partitions,direct if rep in AUDIT_DRAWS else None)
            errors={}
            raw_error=max(close(v["matched"]["fid"]-scores[baseline]["matched"]["fid"],old[fold,rep][k]["FID"])
                          for k,v in scores.items())
            for k in names[1:]:
                errors[k]={m:{p:scores[k][p][m]-scores[baseline][p][m]-(target[k][m]-target[baseline][m])
                              for p in POLICIES} for m in METRICS}
            winners={p:min(names,key=lambda k:scores[k][p]["fid"]) for p in POLICIES}
            records.append(dict(fold=fold,repetition=rep,query_ids_sha256=ordered_id_hash(rows,query[ix]),
                half_A_ids_sha256=[ordered_id_hash(rows,query[a]) for a,b in partitions],
                category_counts=dict(Counter(query_rows[i]["category"] for i in ix)),
                scores=scores,winners=winners,regret={p:target[k]["fid"]-target[best]["fid"] for p,k in winners.items()},
                errors_vs_target=errors,archived_delta_max_error=raw_error))
        fold_stats=summarize(records,names)
        folds.append(dict(fold=fold,split_ids_sha256=hashes,target=target,oracle=best,
                          target_max_reproduction_error=target_error,summary=fold_stats))
        draws.extend(records)
        print(model,fold,fold_stats["mean_paired_regret_change"],flush=True)
    overall=summarize(draws,names)
    old_summary=original["summary"]["native"][str(QUERY)]["FID"]
    close(overall["matched"]["mean_regret"],old_summary["mean_heldout_regret"])
    if overall["matched"]["choices"]!=old_summary["choices"]:
        raise ValueError("Matched baseline choices differ from frozen rank audit")
    audit={key:max(d["scores"][k]["direct_max_absolute_error"][key] for k in names for d in draws
                   if d["repetition"] in AUDIT_DRAWS) for key in ("full","matched_half","crossed_half","adjusted")}
    audit["published_query_delta"]=max(d["archived_delta_max_error"] for d in draws)
    return dict(native_order=names,archives={k:original["archive_sha256"][k] for k in ("reference",*names)},
                historical_rank_sha256=rank.digest(rank_path),folds=folds,overall=overall,draws=draws,numerical_audit=audit)


def markdown(result):
    lines=["# 配对校正 FID 的历史留出验证","","三个原生量化配置在同一批 128 个提示词上竞争。每次在每个类别内分半，"
        "每类在两半的数量最多相差一，整批严格平分。八次分半分别计算配对与交叉半组的经验 FID，两者平均差记为 J。"
        "选择器取 FID₁₂₈ − (1 − 128/2499) J/2 的最小值。每折使用另一侧 2,499 条提示词，"
        "以所选配置减该折最优配置的实际 FID 作为 regret，越低越好。","",
        "| 模型 | 折 | 普通平均 regret | 校正平均 regret | 校正减普通 | 改选次数 | 改选后更好 / 更差 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    labels={"sana":"SANA-1.6B","flux":"FLUX.1-schnell"}
    for k,m in result["models"].items():
        for name,s in [(str(f["fold"]+1),f["summary"]) for f in m["folds"]]+[("合计",m["overall"])]:
            lines.append(f"| {labels[k]} | {name} | {s['matched']['mean_regret']:.6f} | {s['adjusted']['mean_regret']:.6f} | "
                         f"{s['mean_paired_regret_change']:+.6f} | {s['changed_winners']}/{s['count']} | {s['wins']} / {s['losses']} |")
    lines+=["","## 候选相对 SVD 基线的 FID 差值误差","",
            "带符号误差为 128 图估计的候选减基线 FID 差，再减去同一差值的 2,499 图留出实测值。"
            "估计偏差是本方法从普通 FID 差中扣除的量。表内按两折的 128 次查询等权平均。","",
            "| 模型 | 候选 | 估计偏差 | 普通带符号误差 | 校正带符号误差 | 普通 MAE | 校正 MAE |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for k,m in result["models"].items():
        for arm,terms in m["overall"]["candidate_minus_baseline_error"].items():
            f=terms["fid"]
            lines.append(f"| {labels[k]} | {arm} | {f['mean_estimated_bias']:+.6f} | {f['matched']['bias']:+.6f} | "
                         f"{f['adjusted']['bias']:+.6f} | {f['matched']['mae']:.6f} | {f['adjusted']['mae']:.6f} |")
    accepted=result["gate"]["passed"]
    conclusion=("两个模型的平均 regret 均严格下降，满足进入五个既有配置选择阶段的条件。" if accepted else
                "未同时降低两个模型的平均 regret，冻结规则关闭后续五配置选择和新增 GPU 对照。")
    lines+=["","## 门槛判定","",conclusion,"",
        "每模型每折的 64 次查询复用同一查询池和同一留出集，两模型也共享提示词。胜负计数描述这批重叠抽样，"
        "历史留出目标在登记该方法前已经公开。本次新增生成图像为 0。","",
        "[冻结设计](design.json) · [逐次实际 FID、折内目标与误差](result.json) · "
        "[复现脚本](../../../scripts/fid_research/pairing_adjusted_fid.py)","",
        "```bash","PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor .venv/bin/python scripts/fid_research/pairing_adjusted_fid.py","```",""]
    atomic_write_text(OUT/"README.md","\n".join(lines))


def main():
    plan=rank.read(OUT/"design.json")
    if rank.digest(OUT/"design.json")!=DESIGN or any(rank.digest(rank.ROOT/k)!=v for k,v in plan["sources"].items()):
        raise ValueError("Frozen design or historical measurement changed")
    metadata=rank.HIST/"summary.json"
    history=rank.read(metadata)
    manifest=rank.DATA/"test5000.json"
    rows=rank.load_manifest(manifest)
    if rank.digest(manifest)!=history["manifest_sha256"] or len(rows)!=5000:
        raise ValueError("Historical MJHQ corpus changed")
    real,sha=rank.source("mjhq",rows)
    models={k:replay(k,rows,real,sha,history) for k in rank.METHODS}
    by_model={k:m["overall"]["mean_paired_regret_change"]<0 for k,m in models.items()}
    code=[Path(__file__).resolve(),Path(rank.__file__),Path(__file__).with_name("pixart_cross_reference_fid.py"),
          Path(__file__).with_name("benchmark_paired_objectives.py"),Path(__file__).with_name("selector_local_bures.py"),
          rank.ROOT/"scripts/search_fid_features.py"]
    result=dict(design_sha256=DESIGN,code_sha256={str(p.relative_to(rank.ROOT)):rank.digest(p) for p in code},
                historical_summary_sha256=rank.digest(metadata),manifest_sha256=rank.digest(manifest),new_images=0,
                query_n=QUERY,target_n=TARGET,halves=PARTS,partition_salt=SALT,direct_audit_draws=AUDIT_DRAWS,
                libraries=dict(numpy=np.__version__,scipy=scipy.__version__),models=models,
                gate=dict(passed=all(by_model.values()),strict_regret_improvement=by_model))
    rank.save(OUT/"result.json",result)
    markdown(result)
    print(result["gate"],flush=True)


if __name__=="__main__":
    main()
