"""Check precomputed FID40 directions on five physical weights using new generated prompts."""
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import pixart_gain_finite_difference as fd
import pixart_gain_fid_context as data
import pixart_physical_line_search as line
from pixart_last_step_fit import read
from pixart_terminal_gradient import digest
from pixart_trajectory_metric import training_reference
from search_fid_features import fid_terms

OUT = line.OUT.parent / "trajectory_gain_search_transfer_v1"
PLAN_SHA = "55c01cefd06a96303838f23743063a9842e1ed2987d43d5cee03b035d163013d"


def diagnostic(actual, estimate, labels):
    obs = np.array([actual[k] for k in labels])
    pred = np.array([estimate[k] for k in labels])
    pairs = [(i,j) for i,j in combinations(range(len(labels)), 2)]
    agreement = sum(np.sign(obs[i]-obs[j]) == np.sign(pred[i]-pred[j]) for i,j in pairs)
    return dict(signed_moves_agree=int((np.sign(obs[1:]) == np.sign(pred[1:])).sum()),
                noncenter_points=len(obs)-1, pairs_agree=int(agreement), pairs=len(pairs),
                observed_range=float(np.ptp(obs)), predicted_range=float(np.ptp(pred)),
                spearman=float(spearmanr(obs, pred).statistic))


def run():
    p = OUT / "protocol.json"
    root = line.parent.ROOT
    if digest(p) != PLAN_SHA:
        raise ValueError("Changed directional predictions")
    protocol = read(p)
    if any(digest(root/k) != sha for k,sha in protocol["sources"].items()):
        raise ValueError("Changed training gradient or search execution")
    spec, panels = line.load()
    rows = panels["search"]
    labels = protocol["labels"]
    center = protocol["center"]
    assert labels[0] == center
    banks, receipt, _, selection = fd.verified_peer("search", spec, rows, line.embedding_receipt(rows))
    reals = {"matched100":banks["reference"], "training2500":training_reference(rows)}
    if data.array_sha(reals["training2500"]) != read(fd.OUT/"fit/completion.json")["real_features"]:
        raise ValueError("The FID40 real training feature bank changed")
    scores = {k:{arm:fid_terms(banks[arm], ref)["fid"] for arm in labels} for k,ref in reals.items()}
    moves = {k:{a:v-vs[center] for a,v in vs.items()} for k,vs in scores.items()}
    estimates = protocol["predicted_deltas"]
    diagnostics = {k:{a:diagnostic(m, e, labels) for a,e in estimates.items()} for k,m in moves.items()}
    reversals = [a for a in labels[1:] if np.sign(moves["matched100"][a]) != np.sign(moves["training2500"][a])]
    result = dict(design=PLAN_SHA, selection_sha256=digest(selection), generated_n=len(rows),
                  reference_n={k:len(v) for k,v in reals.items()}, generated_archives=receipt["feature_sha256"],
                  reference_features_sha256={k:data.array_sha(v) for k,v in reals.items()}, scores=scores,
                  deltas=moves, predictions=estimates, diagnostics=diagnostics,
                  reference_changes_sign_on=reversals, additional_images=0)
    line.poll.store_result(OUT / "result.json", result)
    lines = ["# 训练 FID 方向在 100 条新提示词上的检验", "",
             "在六臂搜索完成前，以 40 条训练轨迹得到的 K/V 方向预测四种静态权重相对中心的 FID 变化。"
             "五组实际 FID 使用同一批 100 条新提示词的生成图。两次计分分别使用原训练参考和提示词匹配参考。", "",
             "| 权重 | 匹配参考 FID100 | 相对中心 | 固定 2500 参考 FID | 相对中心 |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for a in labels:
        lines.append(f"| {a} | {scores['matched100'][a]:.4f} | {moves['matched100'][a]:+.4f} | "
                     f"{scores['training2500'][a]:.4f} | {moves['training2500'][a]:+.4f} |")
    lines += ["", "| 训练方向 | 参考图数 | 四个方向同号 | 十对排序一致 | Spearman ρ | 预测变幅 | 实测变幅 |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key in ("training2500", "matched100"):
        for method,t in diagnostics[key].items():
            lines.append(f"| {method} | {len(reals[key])} | {t['signed_moves_agree']}/4 | "
                         f"{t['pairs_agree']}/10 | {t['spearman']:.2f} | {t['predicted_range']:.4f} | "
                         f"{t['observed_range']:.4f} |")
    lines += ["", f"在同一批生成图上更换参考集，四个 ΔFID 中有 {len(reversals)} 个变号。"
              "十对排序共享相同的五个配置，样本量不足以估计总体排序相关。", "",
              "[预测登记](protocol.json) · [特征来源、预测与实测明细](result.json)"]
    (OUT/"README.md").write_text("\n".join(lines)+"\n")
    return result


if __name__ == "__main__":
    run()
