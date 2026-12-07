"""Resolve the frozen OAS-FD selector through ordinary held-out FID, on CPU."""
import argparse
from pathlib import Path

import numpy as np

from atomic_metadata import atomic_write_text
import oas_fid_selection as oas
import plot_fid_latency as plot
import plot_pixart_poll as peer

poll = peer.poll
OUT = oas.OUT
FROZEN = {
    "design.json": "6f2dec18cfdeb2840960d4ec2f678932b0c8dd825a5adced5818845135655f2c",
    "pixart_choice.json": "cddc7a1cad088c45c574a1243308ae44a023fc168ad9683bca9c25d7648fcbf6",
    "sana.json": "d896087a04e01a88ae288b405cb20385a51d5c93f5c8b13a060f3ec449adbcf3",
    "flux.json": "20a2716ff9d02cf4763c273bbc585fd5a3bbe7686fdfb0b5105059ec2ddb0621",
}
ARM_ROOTS = {"secant_0": poll.fd.OUT, "poll": poll.OUT}
ROLES = {"secant_0": poll.EXTRAPOLATED, "poll": poll.POLL}
CPU_COMMAND = ("env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 "
               "PYTHONPATH=artifacts/software/triton34:src:scripts:scripts/fid_research:vendor/deepcompressor "
               ".venv/bin/python scripts/fid_research/oas_fid_outcome.py")


def match(actual, expected):
    """Compare nested scientific records including every recorded field."""
    if isinstance(actual, dict) and isinstance(expected, dict) and actual.keys() == expected.keys():
        for key in actual:
            match(actual[key], expected[key])
    elif isinstance(actual, list) and isinstance(expected, list) and len(actual) == len(expected):
        for a, b in zip(actual, expected, strict=True):
            match(a, b)
    elif isinstance(actual, (float, int)) and isinstance(expected, (float, int)):
        if not np.isclose(actual, expected, rtol=0, atol=1e-7):
            raise ValueError(f"Numeric receipt mismatch {actual} vs {expected}")
    elif actual != expected:
        raise ValueError("Receipt fields or values changed")


def frozen_inputs():
    for name, sha in FROZEN.items():
        plot.require(plot.digest(OUT / name) == sha, f"Frozen input changed: {name}")
    design = oas.registered()
    oas.forecast()
    choice = plot.read(OUT / "pixart_choice.json")
    implementation = plot.digest(Path(oas.__file__))
    summaries = {}
    for model in ("sana", "flux"):
        old = oas.audit.OUT / (model + "_rank.json")
        r = plot.read(OUT / (model + ".json"))
        draws = r["draws"]
        plot.require(r["design"] == design and r["implementation"] == implementation and
                     r["source"] == plot.digest(old) and r["n"] == 128 and r["heldout"] == 2499 and
                     len(draws) == 128 and {(d["fold"], d["rep"]) for d in draws} ==
                     {(f, i) for f in range(2) for i in range(64)}, "Historical selector provenance changed")
        variant, baseline = oas.audit.METHODS[model]
        arms = [baseline, variant, *oas.audit.EXTRA[model][:-1]]
        targets = plot.read(old)["fold_targets"]
        generated, reference = [], []
        for d in draws:
            target = r["folds"][d["fold"]]["target"]
            match({a: targets[d["fold"]][a] for a in arms}, target)
            best = min(arms, key=target.get)
            scores = {"ordinary": d["ordinary"], "oas": {a: d["shrunk"][a]["distance"] for a in arms}}
            for policy, values in scores.items():
                pick = min(arms, key=values.get)
                plot.require(pick == d["picks"][policy], "Historical choice changed")
                match(target[pick] - target[best], d["regret"][policy])
                for a in arms:
                    if a != baseline:
                        match(values[a] - values[baseline] - (target[a] - target[baseline]), d["error"][a][policy])
            alpha = d["shrunk"][baseline]["alpha_reference"]
            plot.require(all(d["shrunk"][a]["alpha_reference"] == alpha for a in arms),
                         "Reference shrinkage differs within one draw")
            reference.append(alpha)
            generated.extend(d["shrunk"][a]["alpha_generated"] for a in arms)
        summary = oas.summarize(draws)
        match(summary, r["summary"])
        summaries[model] = dict(summary, alpha_generated_mean=float(np.mean(generated)),
                                alpha_reference_mean=float(np.mean(reference)))
    gains = {}
    for arm, root in ARM_ROOTS.items():
        selection = plot.read(root / "search/selection.json")
        score = choice["scores"][arm]
        plot.require(selection["winner"] == arm and selection["points"][arm] == selection["gains"] and
                     selection["physical"][arm] == score["packed"] and
                     selection["sources"][arm]["feature_sha256"] == score["features"] and
                     selection["reference_sha256"] == choice["reference"], "Frozen FID100 source changed")
        match(selection["scores"][arm]["fid"], score["ordinary"])
        gains[arm] = selection["gains"]
    return summaries, choice, gains


def policy_contrast(picks, physical, banks, real, labels, archived):
    """Verify the source's poll-minus-secant contrast, then evaluate OAS choice minus ordinary choice."""
    plot.require(set(physical) == set(banks) == set(oas.PAIR) and
                 set(picks) == {"oas", "ordinary"} and set(picks.values()) <= set(banks) and
                 len(set(physical.values())) == len(oas.PAIR), "Invalid registered physical candidate pair")
    forward = poll.paired_estimates(banks["poll"], banks["secant_0"], real, labels)
    match(forward, archived)
    if picks["oas"] == "poll" and picks["ordinary"] == "secant_0":
        return forward
    return poll.paired_estimates(banks[picks["oas"]], banks[picks["ordinary"]], real, labels)


def measure(choice, gains):
    spec, panels = poll.load()
    rows = panels["confirm"]
    completed = {a: root / "confirm/completion.json" for a, root in ARM_ROOTS.items()}
    selections = {a: plot.digest(root / "search/selection.json") for a, root in ARM_ROOTS.items()}
    physical = {a: choice["scores"][a]["packed"] for a in oas.PAIR}
    end, banks, (refhash, real) = peer.stage_banks(plot, "confirm", spec, rows, gains["poll"],
                                                   physical["poll"], selections["poll"])
    fd = plot.read(completed["secant_0"])
    plot.require(len(rows) == 400 and fd["status"] == "measured" and fd["selection"] == selections["secant_0"] and
                 end["peers"][poll.EXTRAPOLATED] == plot.digest(completed["secant_0"]) and
                 end["selected_physical"] == physical["poll"] and
                 fd["reference_sha256"] == end["reference_sha256"] == refhash, "Independent endpoint sources changed")
    arms, matrices = {}, {}
    for a, role in ROLES.items():
        src = end["sources"][role]
        sha, matrix = banks[role]
        plot.require(end["points"][role] == gains[a] and src["physical"] == physical[a] and
                     sha == src["feature_sha256"], "Frozen arm does not match its held-out measurement")
        arms[a] = dict(src, gains=gains[a], ordinary_fid=end["scores"][role]["fid"])
        matrices[a] = matrix
    fd_src = fd["sources"]["secant"]
    secant = arms["secant_0"]
    plot.require((fd_src["physical"], fd_src["relative_features"], fd_src["feature_sha256"]) ==
                 (secant["physical"], secant["features"], secant["feature_sha256"]), "Two secant sources disagree")
    match(fd["scores"]["secant"], end["scores"][poll.EXTRAPOLATED])
    contrast = policy_contrast(choice["picks"], physical, matrices, real, poll.groups(rows),
                               end["contrasts"][poll.EXTRAPOLATED])
    for policy, role in (("oas", "candidate"), ("ordinary", "original")):
        match(contrast["full"][role]["fid"], arms[choice["picks"][policy]]["ordinary_fid"])
    distinct = physical[choice["picks"]["oas"]] != physical[choice["picks"]["ordinary"]]
    return dict(n=len(rows), reduction="ordinary", scorer=spec["scorer"], manifest=spec["panels"]["confirm"]["manifest"],
                reference_feature_sha256=refhash, arms=arms, frozen_picks=choice["picks"],
                selections=selections, completions={a: dict(path=plot.rel(p), sha256=plot.digest(p)) for a,p in completed.items()},
                contrast_orientation="oas_selected_minus_ordinary_selected", paired=contrast,
                different_physical_choices=distinct, condition_passed=bool(distinct and contrast["full"]["delta"]["fid"] < 0))


def markdown(history, choice, gains, pending, outcome):
    lines = ["# OAS 收缩距离监督量化选参", "",
             "在 2,048 维 Inception 特征上，100 张图的经验协方差秩最多为 99。OAS 分别收缩生成图和真实图的协方差，"
             "保持均值项和全部特征维度。两个选参指标都取各自分数最低的配置，留出集统一以普通 FID 判定。",
             "", "## 两个模型的历史回放", "",
             "每个模型有三个原生量化配置。每折抽取 128 张图做选择，在另一折的 2,499 张图上计算所选配置"
             "相对当折最优配置的普通 FID 差值（regret，越小越好）。两折各重复 64 次，重复抽样有重叠。"
             "预测误差指相对基线的 FID 差值预测与留出集实测差值之间的平均绝对误差。", "",
             "| 模型 | 普通 FID regret | OAS regret | 普通 FID 预测误差 | OAS 预测误差 | 选择不同 |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    names = {"sana": "SANA-1.6B", "flux": "FLUX.1-schnell"}
    for model, h in history.items():
        a, b = h["ordinary"], h["oas"]
        lines.append(f"| {names[model]} | {a['mean_regret']:.4f} | {b['mean_regret']:.4f} | "
                     f"{a['mean_absolute_delta_error']:.4f} | {b['mean_absolute_delta_error']:.4f} | {h['different_picks']}/128 |")
    lines += ["", "| 模型 | 原生配置 | 普通 FID 选中次数 | OAS 选中次数 |", "| --- | --- | ---: | ---: |"]
    for model, h in history.items():
        for a, count in h["ordinary"]["choices"].items():
            lines.append(f"| {names[model]} | `{a}` | {count} | {h['oas']['choices'].get(a, 0)} |")
    for model, h in history.items():
        lines += ["", f"{names[model]} 的生成图和真实图平均收缩系数分别为 {h['alpha_generated_mean']:.4f}、"
                  f"{h['alpha_reference_mean']:.4f}（真实图每次抽样计一次）。"]
    lines += ["", "OAS 在两个模型上都减小了差值预测误差，但按它选中的配置在留出集上平均 regret 都有所增加。"
              "两个模型均须严格降低 regret 的预注册条件已失败。", "", "## PixArt-Σ 的前瞻比较", "",
              "训练时仅比较以下两个打包权重。每项使用相同 100 条提示词和匹配的 100 张真实图。两种监督各自在列内排序。", "",
              "| 配置 | K 增益 | V 增益 | 普通 FID100 | OAS-FD100 | 选中此配置的监督 |",
              "| --- | ---: | ---: | ---: | ---: | --- |"]
    picks = choice["picks"]
    for a in oas.PAIR:
        k, v = gains[a]
        s = choice["scores"][a]
        selected = "、".join(name for p, name in (("oas", "OAS-FD"), ("ordinary", "普通 FID")) if picks[p] == a) or "—"
        lines.append(f"| `{a}` | {k:.6f} | {v:.6f} | {s['ordinary']:.4f} | {s['oas']['distance']:.4f} | {selected} |")
    secant, poll_score = (choice["scores"][a] for a in oas.PAIR)
    mean_delta = secant["oas"]["mean"] - poll_score["oas"]["mean"]
    cov_delta = secant["ordinary"] - poll_score["ordinary"] - mean_delta
    shrunk_delta = secant["oas"]["covariance"] - poll_score["oas"]["covariance"]
    lines += ["", f"以 `secant_0` 减 `poll`，两种指标共用的均值项差为 {mean_delta:+.4f}。"
              f"普通 FID 的协方差项差为 {cov_delta:+.4f}，收缩后变为 {shrunk_delta:+.4f}，改变了训练集排序。"]
    if pending:
        files = "、".join(f"`{p.relative_to(oas.audit.ROOT)}`" for p in pending)
        lines += ["", f"独立 400 图的配对判读待完成，尚缺 {files}。两项普通部署回执齐全后发布绝对 FID、配对差和区间。"]
    else:
        held = outcome["heldout"]
        lines += ["", "| 配置 | 独立普通 FID400 |", "| --- | ---: |"]
        for a in oas.PAIR:
            lines.append(f"| `{a}` | {held['arms'][a]['ordinary_fid']:.4f} |")
        diff = held["paired"]["full"]["delta"]["fid"]
        lo, hi = held["paired"]["intervals"]["fid"]["approximate_t95"]
        grade = "满足" if held["condition_passed"] else "未满足"
        lines += ["", f"OAS 所选减普通 FID 所选的 ΔFID400 为 **{diff:+.4f}**，十个类别平衡删组的近似 95% t 区间"
                  f"为 [{lo:+.4f}, {hi:+.4f}]。物理配置不同且普通 FID400 严格降低的前瞻条件{grade}。"
                  "注册规则以差值符号判定。每项得分、配对删组和源文件哈希见 [outcome.json](outcome.json)。"]
    lines += ["", "历史门槛已关闭 OAS 监督的追加生成。历史回放、选参和前瞻判读本身新增图像均为 0。"
              "400 图来自已注册的两项独立评测。", "",
              "[注册设计](design.json) · [冻结的 PixArt 选择](pixart_choice.json) · "
              "[SANA 逐次选择](sana.json) · [FLUX 逐次选择](flux.json)", "",
              "在仓库根目录重建报告。两项回执完成后将最后一个参数改为 `outcome` 可要求立即验收。", "",
              "```bash", CPU_COMMAND + " report", "```", ""]
    return "\n".join(lines)


def run(stage):
    history, choice, gains = frozen_inputs()
    pending = [r / "confirm/completion.json" for r in ARM_ROOTS.values() if not (r / "confirm/completion.json").is_file()]
    path = OUT / "outcome.json"
    if pending and (stage == "outcome" or path.exists()):
        raise FileNotFoundError("Missing ordinary FID400 completion: " + ", ".join(map(str, pending)))
    result = None
    if not pending:
        heldout = measure(choice, gains)
        passed = {m: h["oas"]["mean_regret"] < h["ordinary"]["mean_regret"] for m, h in history.items()}
        result = dict(status="measured", frozen_sha256=FROZEN, historical=history, heldout=heldout,
                      historical_pass=passed, advance_to_generation=all(passed.values()) and heldout["condition_passed"],
                      new_images=0)
        poll.store_result(path, result)
    atomic_write_text(OUT / "README.md", markdown(history, choice, gains, pending, result))
    print("pending" if pending else "measured", OUT / "README.md", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("report", "outcome"))
    run(parser.parse_args().stage)
