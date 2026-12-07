"""Retrospective balanced-reference FID analysis with frozen generated images; CPU only."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

import pixart_search_reference_choice as choice
from atomic_metadata import atomic_write_text
from pixart_gain_fid_context import array_sha
from pixart_trajectory_metric import training_reference
from real_fit_reference import OUT as REFERENCE
from search_fid_features import digest, fid_terms

OUT = choice.parent.OUT.parent / "trajectory_gain_search_transfer_v1" / "reference_partitions"
SALT = "pixart-ref-curves-v1"
SIZES = (100, 250, 500, 1250, 2500)
ARMS = choice.ELIGIBLE
FIRST, SECOND = "terminal_1", "full_0"
RULE = ("Sort separately in each category by SHA256(UTF8('pixart-ref-curves-v1' + NUL + id)), tie by ID. "
        "Interleave sorted categories at each within-category position. For each n cut the same sequence "
        "into consecutive disjoint blocks of n. Index positions are zero-based in the frozen real2500 manifest. "
        "Score all six original generated banks against every block, first minimum in original arm order.")


def order(rows):
    ids = [r["id"] for r in rows]
    counts = Counter(r["category"] for r in rows)
    if len(counts) != 10 or set(counts.values()) != {250} or len(set(ids)) != 2500:
        raise ValueError("Expected ten categories with 250 distinct rows each")
    def key(i):
        return hashlib.sha256((SALT+"\0"+ids[i]).encode("utf8")).digest(), ids[i]
    bins = [sorted((i for i,r in enumerate(rows) if r["category"] == c), key=key) for c in sorted(counts)]
    return [i for batch in zip(*bins, strict=True) for i in batch]


def evaluate(banks, real):
    scores = {arm:fid_terms(banks[arm],real)["fid"] for arm in ARMS}
    if not np.isfinite(list(scores.values())).all():
        raise ValueError("Nonfinite empirical FID")
    return dict(scores=scores, winner=min(ARMS,key=scores.__getitem__), delta=scores[FIRST]-scores[SECOND])


def stats(values):
    return dict(mean=float(np.mean(values)), min=min(values), max=max(values))


def score_check(observed, recorded):
    if set(observed) != set(recorded) or any(not np.isfinite(recorded[k]["fid"]) or
            abs(observed[k]-recorded[k]["fid"])>1e-7 for k in observed):
        raise ValueError("Archived reference-choice FIDs disagree")


def run():
    spec, panels = choice.parent.load()
    query = panels["search"]
    banks, source, _, peer = choice.fd.verified_peer("search",spec,query,choice.embedding_receipt(query))
    previous = choice.read(choice.OUT/"selection.json")
    peer_source = choice.read(peer)
    if (previous["stage"]!="search" or previous["n"] != 100 or previous["real_n"]!={"matched100":100,"training2500":2500}
            or set(banks) != set(ARMS)|{"reference"} or len(set(peer_source["physical"].values())) != 6
            or tuple(previous["eligible"])!=ARMS or previous["physical"] != peer_source["physical"]
            or previous["design"]!=choice.DESIGN or previous["impl"]!=digest(choice.OUT/"implementation.json")
            or previous["manifest"]!=spec["panels"]["search"]["manifest"] or previous["parent"]!=digest(peer)
            or spec["scorer"]["weights"]!=choice.read(REFERENCE/"protocol.json")["scoring"]["weights_sha256"]
            or source["feature_sha256"]!=previous["feature_sha256"]):
        raise ValueError("The six actual native 100-prompt banks or parent search changed")
    real = training_reference(sum(panels.values(),[]))
    ref_rows = choice.read(REFERENCE/"manifest.json")
    ref_src = choice.read(REFERENCE/"real_fit2500.json")
    original_images = hashlib.sha256("\n".join(digest(Path(r["reference_image"])) for r in ref_rows).encode()).hexdigest()
    if (Counter(r["category"] for r in query) != {c:10 for c in set(r["category"] for r in ref_rows)}
            or original_images != ref_src["image_hashes_sha256"]
            or previous["reference_features_sha256"] != {choice.LARGE:array_sha(real), choice.MATCHED:array_sha(banks["reference"])}):
        raise ValueError("Matched or independent reference changed")
    indices = order(ref_rows)
    matched = evaluate(banks,banks["reference"])
    score_check(matched["scores"],source["scores"])
    score_check(matched["scores"],previous["scores"][choice.MATCHED])
    per_n = {}
    for n in SIZES:
        partitions=[]
        for start in range(0,len(indices),n):
            ix = indices[start:start+n]
            if (len(ix)!=n or set(Counter(ref_rows[i]["category"] for i in ix).values()) != {n//10}):
                raise ValueError("Unbalanced reference partition")
            partitions.append(dict(partition=start//n, reference_indices=ix, **evaluate(banks,real[ix])))
        frequencies = Counter(p["winner"] for p in partitions)
        per_n[str(n)] = dict(partition_count=len(partitions), winners={k:frequencies[k] for k in ARMS},
            fid={k:stats([p["scores"][k] for p in partitions]) for k in ARMS},
            delta=stats([p["delta"] for p in partitions]), delta_negative=sum(p["delta"]<0 for p in partitions),
            partitions=partitions)
    entire = per_n["2500"]["partitions"][0]
    score_check(entire["scores"],previous["scores"][choice.LARGE])
    if (matched["winner"],entire["winner"]) != (previous["winners"][choice.MATCHED],previous["winners"][choice.LARGE]):
        raise ValueError("Reconstructed winners differ")
    small = per_n["100"]
    return dict(design=RULE, descriptive=True, target="terminal_1 minus full_0", salt=SALT, tie_order=list(ARMS),
        generated_n=100, new_images=0, distinct_physical_images=600,
        matched_100=matched, matched_ids=[r["id"] for r in query],
        matched_delta_in_independent_100_range=small["delta"]["min"]<=matched["delta"]<=small["delta"]["max"],
        independent_100_deltas_ge_matched=sum(z["delta"]>=matched["delta"] for z in small["partitions"]),
        reference_scales=per_n, source=dict(script=digest(Path(__file__)),query_manifest=previous["manifest"],
            peer_selection=digest(peer),candidate_physical=previous["physical"],feature_archives=source["feature_sha256"],
            search_reference_choice=digest(choice.OUT/"selection.json"),fixed_reference_features=previous["reference_features_sha256"],
            real2500_archive_sha256=ref_src["sha256"],real2500_manifest=str((REFERENCE/"manifest.json").relative_to(choice.parent.ROOT)),
            real2500_manifest_sha256=digest(REFERENCE/"manifest.json"),real2500_ordered_images_sha256=original_images))


def markdown(r):
    matched=r["matched_100"]; series=r["reference_scales"]
    lines=["# 固定 PixArt-Σ 的 600 张生成图，更换真实参考图后 FID 怎样选参", "",
           "六组原生 NVFP4 配置各有相同 100 个提示词和种子的实测图像。每次只改变真实参考图，重算 2048 维 clean Inception 特征的经验 FID。"
           "独立真实库按十个 MJHQ 类别等权，列出的每个规模都将同一份库划分为互不重叠、等规模的组。每对规模共用一套排序，"
           "100 与 250 等分组的边界并非全部嵌套。此分析在 100 张匹配参考与全部 2,500 张独立参考的赢家已知后设计。", "",
           "ΔFID 定义为 `terminal_1` 减 `full_0`，负值表示前者更好。各臂列给出在全部六个配置中取得最低 FID 的组数。", "",
           "| 真实图数 | 组数 | "+" | ".join(f"`{k}`" for k in ARMS)+" | ΔFID 均值 | ΔFID 范围 | ΔFID < 0 的组数 |",
           "| ---: | ---: | "+" | ".join(["---:"]*len(ARMS))+" | ---: | ---: | ---: |"]
    for key,s in series.items():
        d=s["delta"]
        lines.append(f"| {key} | {s['partition_count']} | "+" | ".join(str(s["winners"][k]) for k in ARMS)+
                     f" | {d['mean']:+.3f} | [{d['min']:+.3f}, {d['max']:+.3f}] | {s['delta_negative']} |")
    sm=series["100"]; x=matched["delta"]; winner=matched["winner"]
    within="落在" if r["matched_delta_in_independent_100_range"] else "超出"
    lines += ["",f"100 张提示词匹配的真实参考给出 `{winner}` 最优，ΔFID **{x:+.4f}**，{within}独立 100 张各组的实测范围。"
              f"25 组中有 {r['independent_100_deltas_ge_matched']} 组达到或超过该差值。"
              f"独立参考全集给出 `{series['2500']['partitions'][0]['winner']}` 最优，ΔFID **{series['2500']['delta']['mean']:+.4f}**。",
              "", "| 配置 | 匹配 100 张 FID | 独立 100 张的平均 FID | 独立 2,500 张 FID |",
              "| --- | ---: | ---: | ---: |"]
    for k in ARMS:
        lines.append(f"| `{k}` | {matched['scores'][k]:.4f} | {sm['fid'][k]['mean']:.4f} | {series['2500']['fid'][k]['mean']:.4f} |")
    lines += ["",f"独立 100 张参考的 {sm['delta_negative']}/25 组都把 `terminal_1` 排在 `full_0` 之前；六臂整体排名中 `terminal_1` 赢了 {sm['winners'][FIRST]} 组，`full_0` 赢了 {sm['winners'][SECOND]} 组。换用相同数量的独立参考已足以翻转这两个配置的顺序。", "",
              "这里的分组完全确定。各行共享同一批生成图，各规模重复使用同一真实库。"
              "这些极值和胜率描述当前 600 张生成图、当前参考库和固定分组；单次完整参考评测无法估计同规模重新抽库的变动。"
              "匹配参考与独立参考还分别使用 GPU 和 CPU 提取，使用相同 Inception 权重，两者的差值也包含参考图身份与提取实现的影响。",
              "", "[43 组的六臂 FID、参考行号及来源哈希](result.json) · [六臂父实验](../../search_reference_choice_v1/selection.json) · "
              "[可复现程序](../../../../scripts/fid_research/pixart_reference_partition_fid.py)", "",
              "```bash","export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=1",
              "export PYTHONPATH=artifacts/software/triton34:src:scripts:scripts/fid_research:vendor/deepcompressor",
              ".venv/bin/python scripts/fid_research/pixart_reference_partition_fid.py","```",""]
    return "\n".join(lines)


if __name__=="__main__":
    result=run()
    OUT.mkdir(exist_ok=True,parents=True)
    atomic_write_text(OUT/"result.json",json.dumps(result,indent=2,allow_nan=False)+"\n")
    atomic_write_text(OUT/"README.md",markdown(result))
    print("matched",result["matched_100"]["delta"],[(n,v["winners"],v["delta"]) for n,v in result["reference_scales"].items()])
