"""Replay the frozen generated-category weighting on the SANA and schnell historical rank panels."""
from collections import Counter
from pathlib import Path

import numpy as np

import flux_dev_category_fid as category
import selector_rank_audit as rank
from atomic_metadata import atomic_write_text

OUT=rank.ROOT/"results/reports/category_weighted_rank_replay"
N=128
POLICIES=("ordinary","balanced")


def summarize(draws,names):
    kept=[d for d in draws if d["comparable"]]
    answer=dict(draw_count=len(draws),comparable=len(kept),excluded=len(draws)-len(kept))
    if not kept:
        return answer
    for policy in POLICIES:
        winners=Counter(d["winners"][policy] for d in kept)
        regrets=[d["heldout_regret"][policy] for d in kept]
        answer[policy]=dict(choices={k:winners[k] for k in names},oracle_count=regrets.count(0.),
                            mean_heldout_regret=float(np.mean(regrets)))
    differences=np.asarray([d["heldout_regret"]["balanced"]-d["heldout_regret"]["ordinary"] for d in kept])
    answer.update(mean_paired_regret_change=float(differences.mean()),
                  changed_selection=sum(d["winners"]["ordinary"]!=d["winners"]["balanced"] for d in kept),
                  lower_regret=int((differences<0).sum()),higher_regret=int((differences>0).sum()),
                  equal_regret=int((differences==0).sum()))
    return answer


def replay(model,rows,real,real_sha,manifest,history,target_counts):
    receipt=rank.OUT/(model+"_rank.json")
    old=rank.read(receipt)
    target_file=rank.HIST/"summary.json"
    if (old["source_sha256"]!=rank.digest(Path(rank.__file__)) or old["parent_summary_sha256"]!=rank.digest(target_file)
            or rank.digest(manifest)!=history["manifest_sha256"] or old["archive_sha256"]["reference"]!=real_sha):
        raise ValueError("Changed historical rank code, reference or cohort")
    i3,baseline=rank.METHODS[model]
    names=(baseline,i3,rank.EXTRA[model][0])
    matrices={}
    for name in names:
        matrices[name],sha=rank.source(model+"_"+name,rows)
        if sha!=old["archive_sha256"][name]:
            raise ValueError("Native feature archive differs from historical rank audit")
    archived={(d["fold"],d["rep"]):d["estimates"] for d in old["draws"] if d["n"]==N}
    reps=history["repetitions"]
    if (reps,history["seed"])!=(64,rank.SEED) or len(archived)!=2*reps:
        raise ValueError("Unexpected historical draws or seeds")
    folds=[]
    all_draws=[]
    for fold,(anchor,query,test) in enumerate(rank.split_rows(rows)):
        sizes=list(map(len,(anchor,query,test)))
        hashes={key:rank.hashlib.sha256("\n".join(rows[i]["id"] for i in ix).encode()).hexdigest()
                for key,ix in (("anchor",anchor),("query",query),("test",test))}
        if sizes!=[1499,1000,2499] or hashes!=history["split_ids_sha256"][fold]:
            raise ValueError("Changed historical anchor/query/target split")
        target={k:rank.fid_terms(matrices[k][test],real[test])["fid"] for k in names}
        target_error=max(abs(v-old["fold_targets"][fold][k]) for k,v in target.items())
        if target_error>1.e-7:
            raise ValueError("Could not reproduce opposite-fold FIDs")
        best=min(names,key=target.__getitem__)
        rng=np.random.default_rng(rank.SEED+fold+100)
        reference=real[anchor].astype(np.float64)
        query_banks={k:v[query].astype(np.float64) for k,v in matrices.items()}
        fixed={k:rank.FixedRealBank(x,reference) for k,x in query_banks.items()}
        draws=[]
        worst=0.
        for rep in range(reps):
            ix=rng.choice(len(query),max(rank.BUDGETS),replace=False)[:N]
            sample=[rows[query[i]] for i in ix]
            labels=[r["category"] for r in sample]
            counts=Counter(labels)
            missing=[c for c in target_counts if counts[c]<2]
            if set(counts)-set(target_counts):
                raise ValueError("Unregistered historical category")
            ordinary={k:fixed[k].terms(ix)["fid"] for k in names}
            delta={k:v-ordinary[baseline] for k,v in ordinary.items()}
            err=max(abs(v-archived[fold,rep][k]["fixed_real_FID"]) for k,v in delta.items())
            worst=max(worst,err)
            if err>1.e-7:
                raise ValueError(f"Historical fixed-real difference changed: {model}/{fold}/{rep}")
            q=dict(fold=fold,rep=rep,query_ids=[r["id"] for r in sample],category_counts=dict(counts),
                   comparable=not missing,under_two=missing,ordinary_fid=ordinary)
            if not missing:
                weights=category.category_weights(labels,target_counts)
                balanced={k:category.weighted_fid(x[ix],reference,weights)["fid"] for k,x in query_banks.items()}
                winners={key:min(names,key=scores.__getitem__) for key,scores in zip(POLICIES,(ordinary,balanced),strict=True)}
                q.update(balanced_fid=balanced,effective_generated_count=float(1/(weights@weights)),winners=winners,
                         heldout_regret={key:target[arm]-target[best] for key,arm in winners.items()})
            draws.append(q)
        all_draws.extend(draws)
        print(model,"fold",fold, "balanced minus ordinary regret",summarize(draws,names).get("mean_paired_regret_change"),flush=True)
        folds.append(dict(fold=fold,split_ids_sha256=hashes,rng_seed=rank.SEED+fold+100,oracle=best,target_fid2499=target,
                          max_target_reproduction_error=target_error,max_ordinary_delta_reproduction_error=worst,
                          summary=summarize(draws,names)))
    return dict(native_order=names,archives={k:old["archive_sha256"][k] for k in ("reference",*names)},
                original_rank_sha256=rank.digest(receipt),folds=folds,draws=all_draws,overall=summarize(all_draws,names))


def write_summary(result):
    lines=["# 生成特征按类别加权的 FID 回放","",
        "对 SANA-1.6B 和 FLUX.1-schnell 的三个既有原生低精度配置，分别在两折各 64 次配对抽样上比较选择器。"
        "每次从同一批 1,000 个 prompt 中抽取 128 个生成特征，以同一折中另 1,499 个真实特征为固定参考。"
        "普通 FID 给生成样本等权，类别加权 FID 给十类各 10% 权重，保持真实参考权重不变。"
        "入选配置用另一折 2,499 个 prompt 的普通 FID 评分。遗憾值是入选配置与该折三个配置中最低 FID 的差，越低越好。","",
        "| 模型 | 折 | 有效抽样 | 普通 FID 选中最优 | 加权 FID 选中最优 | 普通平均遗憾值 | 加权平均遗憾值 | 加权减普通 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    titles={"sana":"SANA-1.6B","flux":"FLUX.1-schnell"}
    for name,model in result["models"].items():
        for fold,s in [(str(f["fold"]+1),f["summary"]) for f in model["folds"]]+[("合计",model["overall"])]:
            if not s["comparable"]:
                lines.append(f"| {titles[name]} | {fold} | 0/{s['draw_count']} | — | — | — | — | — |")
                continue
            a,b=s["ordinary"],s["balanced"]
            lines.append(f"| {titles[name]} | {fold} | {s['comparable']}/{s['draw_count']} | {a['oracle_count']} | {b['oracle_count']} | "
                         f"{a['mean_heldout_regret']:.5f} | {b['mean_heldout_regret']:.5f} | {s['mean_paired_regret_change']:+.5f} |")
    lines.append("")
    for name,model in result["models"].items():
        s=model["overall"]
        if not s["comparable"]:
            lines.extend([f"{titles[name]} 的所有抽样都缺少至少一个类别的足量样本，无法比较选择结果。",""])
            continue
        fold_winners=[f["oracle"] for f in model["folds"]]
        lines.append(f"{titles[name]} 两折在 2,499 图上实测最优的配置依次为 `{fold_winners[0]}`、`{fold_winners[1]}`。"
                     f"类别加权改变了 {s['changed_selection']} 次选择，其中 {s['lower_regret']} 次降低独立折 FID，"
                     f"{s['higher_regret']} 次升高。")
        lines.append("")
    lines+=["两模型使用相同 prompt，重复抽样之间也有重叠。每类至少有两个生成样本的抽样才参与两种方法的配对比较。"
            "这是基于历史图像特征的回顾性迁移评估，新增图像为零。每次的类别计数、三种配置的 FID、选择与遗憾值见结果文件。",
            "", "[逐次结果](result.json) · [复现代码](../../../scripts/fid_research/replay_category_fid_ranks.py)",""]
    atomic_write_text(OUT/"README.md","\n".join(lines))


def main():
    manifest=rank.DATA/"test5000.json"
    rows=rank.load_manifest(manifest)
    real,real_sha=rank.source("mjhq",rows)
    protocol=category.OUT/"protocol.json"
    plan=rank.read(protocol)["plan"]
    target_counts=plan["target_counts"]
    source=Path(category.__file__).resolve().relative_to(rank.ROOT)
    if (plan["source"][str(source)]!=rank.digest(rank.ROOT/source) or len(target_counts)!=10
            or len(set(target_counts.values()))!=1 or set(target_counts)!={r["category"] for r in rows}):
        raise ValueError("Generated weighting implementation or equal category target changed")
    history=rank.read(rank.HIST/"summary.json")
    result=dict(type="retrospective transfer",n_new_images=0,native_configurations=3,target_counts=target_counts,
        category_protocol_sha256=rank.digest(protocol),code_sha256=rank.digest(Path(__file__)),manifest_sha256=rank.digest(manifest),
        weighting_source_sha256=rank.digest(rank.ROOT/source),anchor_n=1499,generated_n=128,test_n=2499,
        inclusion_rule="All target categories need two generated samples. Exclude the same ineligible draws for both policies before comparing.",
        weighting="Direct frozen weighted_fid on each generated subset, same unweighted independent real anchor. Ordinary FID checked against all archived unweighted contrasts.",
        models={k:replay(k,rows,real,real_sha,manifest,history,target_counts) for k in ("sana","flux")})
    rank.save(OUT/"result.json",result)
    write_summary(result)


if __name__=="__main__":
    main()
