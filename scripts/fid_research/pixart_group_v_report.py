"""Replay completed native PixArt group-FID panels and publish a static packed search winner."""
import argparse
from contextlib import ExitStack
import fcntl
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import patch

import torch

from atomic_metadata import atomic_write_text
import pixart_group_v_fit as fit
import pixart_group_v_panels as panels
from plot_pixart_line import archived

line, native = fit.line, fit.native
OUT = fit.OUT
FIG = fit.ROOT / "results/reports/pixart_group_fid"
PACKAGE = OUT / "selected_packed_kv.pt"
MARKERS = dict(fit=OUT/"fit.json", search=OUT/"search/selection.json", confirm=OUT/"confirm/completion.json")
LABEL = {fit.BASE:"原始 SVD32", fit.CENTER:"统一 V=0.5", fit.ANCHOR:"统一 V=0.375",
         fit.DOWN:"高排名块减、低排名块增", fit.UP:"高排名块增、低排名块减"}
STAGES = dict(fit="固定归约训练 FID40（2,500 张真实参考图）", search="独立选参 FID100（100 张真实参考图）",
              confirm="独立普通推理 FID400（400 张真实参考图）")


def replay():
    """Existing stage markers are mandatory for every producer call. Prevent all registry writes and GPU calls."""
    fit.design()
    present = [p.is_file() for p in MARKERS.values()]
    if sorted(present, reverse=True) != present:
        raise ValueError("A later group marker exists before its prerequisite")
    if not present[0]:
        return {}
    def frozen(path, data, immutable=False):
        if not path.is_file() or line.read(path) != data:
            raise ValueError(f"Missing or inconsistent archived run marker at {path}")
    def checked(path, receipt):
        if not path.is_file():
            raise FileNotFoundError(path)
        # The producer compares nested numeric leaves with its fixed BLAS tolerance.
        original(path, receipt)
    original = panels.poll.store_result
    results = {}
    with archived(), ExitStack() as stack:
        stack.enter_context(patch.object(fit, "store_result", checked))
        stack.enter_context(patch.object(panels.poll, "store_result", checked))
        stack.enter_context(patch.object(panels, "record", frozen))
        fit.fit()
        results["fit"] = line.read(MARKERS["fit"])
        if present[1]:
            impl = panels.register()
            spec, rows = panels.load()
            chosen = panels.fit_decision(results["fit"], spec)
            for stage in ("search","confirm"):
                if not MARKERS[stage].is_file():
                    continue
                panels.evaluate(stage, spec, rows[stage], impl, results["fit"], chosen)
                results[stage] = line.read(MARKERS[stage])
    return results


def real_base():
    """Repack 56 original BF16 up matrices from the actual 280-layer native input checkpoint."""
    config = line.read(native.CONFIG)
    if (native.state_fingerprint(native.STATE) != config["state_fingerprint"] or
            len(list(native.STATE.glob("*.pt"))) != 280):
        raise ValueError("Wrong full native base state")
    base = {}
    for name in fit.grid.KV:
        state = torch.load(native.STATE / (name+".pt"), map_location="cpu", weights_only=True, mmap=True)
        base[name] = native.pack_up(state["up"].bfloat16())
    return base, config["state_fingerprint"]


def check_package(package, base, base_sha, role, physical, selection_sha):
    metadata = dict(format=1, model="pixart", winner=role, parent=base_sha, base_packed=fit.signature(base),
                    selected_packed=physical, selection=selection_sha)
    if (package["metadata"] != metadata or set(package["weights"]) != set(base)
            or any(x.dtype != torch.bfloat16 or x.shape != base[k].shape or not torch.isfinite(x).all()
                   for k,x in package["weights"].items())
            or fit.signature(package["weights"]) != physical):
        raise ValueError("The serialized deployment differs from the approved native search weights")


def export(results, destination):
    search = results.get("search", {})
    if search.get("status") != "measured" or not search["advance"]:
        return None
    winner = search["winner"]
    chosen = search["selected_physical"]
    if winner not in (fit.DOWN,fit.UP) or winner != results["fit"]["winner"] or chosen != results["fit"]["physical"][winner]:
        raise ValueError("Only the new, measured, strictly improved FID100 winner can be exported")
    selection_sha = line.digest(MARKERS["search"])
    base, base_sha = real_base()
    banks, physical, _ = fit.weights()
    if (chosen != physical[winner] or base_sha != line.read(OUT/"implementation.json")["base_fingerprint"]
            or any(not torch.equal(base[k], banks[fit.BASE][k]) for k in base)):
        raise ValueError("Search tensors differ from native checkpoint")
    args = (base, base_sha, winner, chosen, selection_sha)
    if not destination.is_file():
        payload = dict(metadata=dict(format=1,model="pixart",winner=winner,parent=base_sha,base_packed=fit.signature(base),
                            selected_packed=chosen,selection=selection_sha),weights=banks[winner])
        destination.parent.mkdir(parents=True,exist_ok=True)
        with NamedTemporaryFile(dir=destination.parent,delete=False) as f:
            tmp = Path(f.name)
        try:
            torch.save(payload,tmp)
            check_package(torch.load(tmp,map_location="cpu",weights_only=True), *args)
            tmp.replace(destination)
        finally:
            tmp.unlink(missing_ok=True)
    check_package(torch.load(destination,map_location="cpu",weights_only=True), *args)
    return destination


def load_native_overlay(path=PACKAGE):
    """Load the ordinary native PixArt pipeline and install the approved 56 packed matrices once."""
    selection = line.read(MARKERS["search"])
    trained = line.read(MARKERS["fit"])
    role = selection.get("winner")
    if (selection.get("status") != "measured" or not selection["advance"] or role not in (fit.DOWN,fit.UP)
            or role != trained["winner"] or selection["fit"] != line.digest(MARKERS["fit"])
            or panels.select(selection["scores"], trained["winner"]) != role
            or selection["selected_physical"] != trained["physical"][role]):
        raise ValueError("Overlay does not have a matching promoted search")
    package = torch.load(path,map_location="cpu",weights_only=True)
    base, sha = real_base()
    check_package(package,base,sha,role,trained["physical"][role],line.digest(MARKERS["search"]))
    deployment = fit.grid.Deployment({fit.BASE:base,role:package["weights"]},mixed=False)
    deployment.activate(role)
    return deployment.native


def confirmation_plot_input(report):
    winner = report.get("winner")
    if report.get("stage") != "confirm" or report.get("status") != "measured" or report["n"] != 400 or winner not in (fit.DOWN,fit.UP):
        raise ValueError("Only a completed independent FID400 qualifies for the comparison figure")
    roles = [winner,fit.ANCHOR,fit.CENTER,fit.BASE]
    seconds = report["timing"]["seconds"]
    if set(report["scores"]) != set(roles) or set(seconds) != set(roles):
        raise ValueError("The four native arms must have jointly recorded FID and timing")
    arms = [dict(role=r,fid=report["scores"][r]["fid"],median_seconds=seconds[r]) for r in roles]
    if any(not math.isfinite(x["fid"]) or x["fid"]<0 or not math.isfinite(x["median_seconds"]) or x["median_seconds"]<=0 for x in arms):
        raise ValueError("Invalid native confirmation measurement")
    return dict(stage="confirm",status="measured",winner=winner,n=400,arms=arms)


def markdown(results, exported=None, figures=()):
    trained = results["fit"]
    g = trained["group_info"]
    lines = ["# PixArt-Σ 原生 NVFP4 分块 V 增益搜索", "",
             "用 STE 和局部物理近似各自得到 28 个块的 V 方向有符号贡献，对两组排名取平均。"
             f"高排名块（从 0 计）为 {g['high']}，低排名块为 {g['low']}。两组合计覆盖两种估计的绝对贡献 "
             f"{g['coverage']['ste']:.1%} 和 {g['coverage']['local']:.1%}。"
             "两个候选取相反的方向，各自将高低组的 V 从 0.375 移至 0.25 或 0.5，其余 V 保持 0.375，K 为 0.5。"
             "SVD32 对照使用原始权重。", ""]
    for stage,title in STAGES.items():
        lines.extend([f"## {title}",""])
        r = results.get(stage)
        if r is None:
            predecessor = results["fit"] if stage == "search" else results.get("search", {})
            if predecessor.get("advance") is False:
                lines.append("前一阶段未满足严格改善条件，依登记规则关闭。")
            elif stage=="confirm" and not trained["advance"]:
                lines.append("训练阶段未满足严格改善条件，依登记规则关闭。")
            else:
                lines.append("等待完整评测回执。")
            lines.append("")
            continue
        if r.get("status") == "not_advanced":
            lines.extend([f"已关闭，新增生成图数 {r['new_images']}。上游未满足严格改善条件。", "",
                          f"[阶段关闭回执]({MARKERS[stage].relative_to(OUT)})。",""])
            continue
        scores = r["scores"] if stage == "fit" else {k:v["fid"] for k,v in r["scores"].items()}
        n, winner = r["n"], r["winner"]
        lines.extend([f"每个配置 {n} 张生成图，新增 {r['new_images']} 张，复用 {n*len(scores)-r['new_images']} 张。",""])
        if stage == "confirm":
            lines += ["| 配置 | FID ↓ | 延迟中位数（秒/图） |","| --- | ---: | ---: |"]
            for arm,score in scores.items():
                lines.append(f"| {LABEL[arm]} | {score:.4f} | {r['timing']['seconds'][arm]:.4f} |")
            lines += ["",f"固定候选为 **{LABEL[winner]}**。同次交错计时每个配置预热 3 次、测量 10 次。",
                      "", "| 选中配置减对照 | ΔFID | Δ均值项 | Δ协方差项 | 配对删除近似 95% 区间（ΔFID） |",
                      "| --- | ---: | ---: | ---: | ---: |"]
            for arm,z in r["contrasts"].items():
                delta=z["full"]["delta"]; lo,hi=z["intervals"]["fid"]["approximate_t95"]
                lines.append(f"| {LABEL[arm]} | {delta['fid']:+.4f} | {delta['mean_squared_distance']:+.4f} | "
                             f"{delta['covariance_distance']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
            lines += ["", f"[计时回执]({os.path.relpath(fit.ROOT / r['timing']['path'],OUT)})",""]
        else:
            lines += ["| 配置 | FID ↓ | 相对统一 V=0.375 的 ΔFID |", "| --- | ---: | ---: |"]
            for arm,score in scores.items():
                lines.append(f"| {LABEL[arm]} | {score:.4f} | {score-scores[fit.ANCHOR]:+.4f} |")
            verdict = "严格改善，晋级" if r["advance"] else "保留原增益，关闭后续测量"
            lines += ["",f"选中 **{LABEL[winner]}**，{verdict}。",""]
        lines += [f"[本阶段评分与逐配置特征来源]({MARKERS[stage].relative_to(OUT)})，"
                  f"SHA-256 `{line.digest(MARKERS[stage])}`。",""]
    if exported is not None:
        lines += ["## 原生部署","", f"从真实 280 层原生基座核对并导出 56 个 BF16 打包上投影。"
                  f"[静态覆盖权重]({os.path.relpath(exported,OUT)})，SHA-256 `{line.digest(exported)}`。","",
                  "在同一仓库环境中调用以下函数，返回已经安装覆盖权重的普通 PixArt 原生流水线。","",
                  "```python","from pixart_group_v_report import load_native_overlay",
                  f"pipe = load_native_overlay({str(exported.relative_to(fit.ROOT) if exported.is_relative_to(fit.ROOT) else exported)!r})","```",""]
    lines += ["[冻结设计](design.json) · [拟合实现回执](implementation.json) · "
              "[复算与导出代码](../../../scripts/fid_research/pixart_group_v_report.py)"]
    if figures:
        lines.append(" · ".join(f"[FID400–Latency {p.suffix[1:].upper()}]({os.path.relpath(p,OUT)})" for p in figures))
    return "\n".join(lines)+"\n"


def report(output=PACKAGE):
    with (OUT/".report.lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        result = replay()
        if "fit" not in result:
            print("Waiting for the measured FID40 marker")
            return
        exported = export(result,output)
        figures = []
        conf = result.get("confirm",{})
        if conf.get("status") == "measured":
            from plot_pixart_group_confirmation import draw
            figures = draw(confirmation_plot_input(conf),FIG)
            if not all(p.is_file() for p in figures):
                raise ValueError("Missing completed FID400 figure files")
        atomic_write_text(OUT/"README.md",markdown(result,exported,figures))
        print("Published",list(result),"export",exported)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export",type=Path,default=PACKAGE,help="Destination of the promoted native packed weight overlay")
    torch.set_num_threads(2)
    report(parser.parse_args().export.resolve())
