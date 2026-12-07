"""Rebuild the time-contrast FID100 fit report using only archived features and queue records."""
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re

from atomic_metadata import atomic_write_text
from compare_flux_supervisors import read_feature
import pixart_time_contrast_confirm as confirm
import pixart_time_contrast_fid as fit
from pixart_last_step_paired2000 import groups, paired_estimates
from search_fid_features import fid_terms

LOG = fit.ROOT/"artifacts/logs/direct_research.log"
ARMS = (fit.STATIC,fit.POS,fit.NEG)


def timestamp_ns(s):
    sec,frac,zone = re.fullmatch(r"(.+T\d\d:\d\d:\d\d)[,.](\d{1,9})([+-]\d\d:\d\d|Z)",s).groups()
    return int(datetime.fromisoformat(sec+zone).timestamp())*10**9+int(frac.ljust(9,"0"))


def fit_time(selected):
    name = "pixart-time-contrast-fit"
    text = LOG.read_bytes().decode("utf-8")
    entries = list(re.finditer(r"^(START|INCOMPLETE|COMPLETE) "+name+r" (\S+)$",text,re.M))
    fit.require([e[1] for e in entries]==["START","COMPLETE"],"Expected one completed fit session in the queue log")
    start,end = entries
    segment = text[start.start():end.end()]
    summary = re.search(r"^FID100 (\S+) (\S+) new images (\d+)$",segment,re.M)
    fit.require(summary and float(summary[1])==selected["u"] and int(summary[3])==selected["new_images"] and
                abs(float(summary[2])-selected["scores"][selected["winner"]]["fid"])<1e-7, "Queue fit output differs from selection")
    elapsed = timestamp_ns(end[2])-timestamp_ns(start[2])
    fit.require(elapsed>0,"Nonpositive fit duration")
    return dict(stage=name,start=start[2],end=end[2],elapsed_ns=elapsed,wall_seconds=elapsed/1e9,
                log=str(LOG.relative_to(fit.ROOT)),start_line=text.count("\n",0,start.start())+1,
                segment_sha256=hashlib.sha256(segment.encode()).hexdigest(),includes="model loading, generation, PNG I/O, feature extraction, FID and weight export")


def analyze():
    gate = confirm.verify_confirm()  # Also replays the completed training on CPU, including original PNGs and packed weights.
    path = fit.OUT/"fit/selection.json"
    selected = fit.read(path)
    fit.require(gate["fit_selection"]==fit.digest(path) and gate["status"]=="not_advanced" and gate["n"]==gate["new_timed_calls"]==0
                and selected["winner"]==fit.STATIC and set(selected["scores"])==set(ARMS),"Different time-contrast outcome")
    rows = fit.read(fit.ROOT/selected["search"]["path"])
    labels = groups(rows)
    for g in range(10):
        c = Counter(r["category"] for r,l in zip(rows,labels,strict=True) if l==g)
        fit.require(len(c)==10 and set(c.values())=={1},"Expected one prompt per category in each of ten groups")
    files = {a:selected["sources"][a]["archive"] for a in ARMS}
    files["reference"] = selected["real_reference"]
    bank = {k:read_feature(fit.ROOT/v["path"],rows,v["sha256"],gate["scorer"])[0] for k,v in files.items()}
    real = bank["reference"]
    scores = {k:fid_terms(bank[k],real) for k in ARMS}
    for arm in ARMS:
        fit.require(all(abs(v-selected["scores"][arm][k])<1e-7 for k,v in scores[arm].items()), "FID100 components changed")
    pairs = {k:paired_estimates(bank[k],bank[fit.STATIC],real,labels) for k in (fit.POS,fit.NEG)}
    return dict(n=len(rows),reference="matched",design=fit.DESIGN,source=fit.proof(path),confirmation=fit.proof(confirm.OUT/"confirm/completion.json"),
                code=fit.proof(Path(__file__).resolve()),sources=files,group_labels=labels.tolist(),
                phase_gains={k:fit.phase_points(fit.VALUES[k]) for k in ARMS},scores=scores,paired=pairs,
                new_images=selected["new_images"],equivalence_images=selected["equivalence_images"],trial_images=selected["trial_images"],
                reused_static_images=selected["reused_static_images"],winner=selected["winner"],u=selected["u"],fit_time=fit_time(selected))


def report(r):
    lines = ["# PixArt-Σ 的前四步与后十六步 K 增益搜索", "",
             "在同一批 100 条 MJHQ 提示词、种子和匹配参考图上，使用原生 NVFP4 和固定次序低秩归约生成 1024 × 1024 图像。"
             "以 `full_0` 的静态 K=0.75、V=0.503151 为起点，仅改变 K。前 4 步使用 0.75 + u，后 16 步使用 0.75 − u/4，使 20 步 K 的平均值保持 0.75。", "",
             "| u | 前 4 步 K | 后 16 步 K | FID100 | ΔFID | Δ均值项 | Δ协方差项 | ΔFID 配对 95% 敏感性区间 |",
             "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for a in ARMS:
        u = fit.VALUES[a]
        k = r["phase_gains"][a]
        delta = [f"{0:+.4f}"]*3
        ci = "—"
        if a!=fit.STATIC:
            p = r["paired"][a]
            delta = [f"{p['full']['delta'][term]:+.4f}" for term in ("fid","mean_squared_distance","covariance_distance")]
            lo,hi = p["intervals"]["fid"]["approximate_t95"]
            ci = f"[{lo:+.4f}, {hi:+.4f}]"
        lines.append(f"| {u:+.3f} | {k['first4'][0]:.5f} | {k['last16'][0]:.5f} | {r['scores'][a]['fid']:.4f} | "
                     +" | ".join(delta)+f" | {ci} |")
    clock = r["fit_time"]
    lines += ["", "Δ 取候选减静态权重。两种扰动的训练 FID 都升高，按预设规则保留静态权重。正向扰动虽缩小特征均值差，"
              "协方差项的增加超过了该收益；负向扰动的两项均增加。两个区间使用同一组类别均衡的十个删组，"
              "每组从两个生成臂和匹配参考集中同步删除每类一条提示词，以 t(9) 计算。这里的区间描述同一训练样本的敏感性。", "",
              f"队列记录的拟合阶段总耗时为 **{clock['wall_seconds']:.3f} 秒**（{clock['start']} 至 {clock['end']}）。"
              f"这段时间包括模型加载、{r['equivalence_images']} 张静态复现图与 {r['trial_images']} 张候选图的生成、PNG 读写、"
              f"Inception 特征提取、评分和权重导出。静态臂复用了 {r['reused_static_images']} 张已归档图。"
              "此次选择关闭了独立 FID400 分支，后续新增确认图和部署测速调用均为零。", "",
              "[逐臂完整 FID 与删组分数](fit/search_diagnostics.json) · [模型选择与权重](fit/selection.json) · "
              "[关闭回执](confirm/completion.json) · [原始队列日志](../../../artifacts/logs/direct_research.log)", "",
              "在仓库根目录执行以下命令可从归档重算。", "",
              "```bash","CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \\",
              "  PYTHONPATH=artifacts/software/triton34:src:scripts:scripts/fid_research:vendor/deepcompressor \\",
              "  .venv/bin/python scripts/fid_research/pixart_time_contrast_report.py","```",""]
    return "\n".join(lines)


if __name__=="__main__":
    fit.torch.set_num_threads(2)
    result = analyze()
    atomic_write_text(fit.OUT/"fit/search_diagnostics.json",json.dumps(result,indent=2,allow_nan=False)+"\n")
    atomic_write_text(fit.OUT/"README.md",report(result))
    print(fit.OUT/"README.md")
