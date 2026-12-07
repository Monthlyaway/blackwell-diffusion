"""Evaluate how the five-point image-FID decision varies with its prompt budget."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from atomic_metadata import atomic_write_text
from pixart_last_step_paired2000 import objhash
from pixart_scope_baselines400 import timing_order, validate_timing
import sana_local_vs_fid_confirm as trial
from selector_rank_audit import OnQuery
from search_fid_features import digest, fid_terms
from search_gains import record

OUT = trial.OUT
PARENT = trial.PARENT
SEED = 913147
REPEATS = 128
SIZES = (20, 40, 80, 120)


def matched(path, expected, ids):
    if digest(path) != expected:
        raise ValueError(f'Feature checksum changed at {path}')
    with np.load(path, allow_pickle=False) as saved:
        x = saved['features']
        if (saved['ids'].tolist() != ids or x.shape != (len(ids), 2048)
                or x.dtype != np.float32 or not np.isfinite(x).all()):
            raise ValueError(f'Misaligned cached image features at {path}')
    return x.astype(np.float64)


def audit():
    choice = trial.read(OUT/'selection.json')
    search = trial.read(PARENT/'selection.json')
    names = list(choice['five_probe_fid128'])
    rows = trial.read(PARENT/'search128.json')
    ids = [r['id'] for r in rows]
    hashes = search['reports']['probes']['feature_sha256']
    if (choice['parent_selection_sha256'] != digest(PARENT/'selection.json') or len(names) != 5
            or set(hashes) != {*names, 'reference'} or len(set(ids)) != 128):
        raise ValueError('Expected the frozen five-arm SANA FID128 search')
    folder = PARENT/'probes128/features'
    real = matched(folder/'reference.npz', hashes['reference'], ids)
    rr = real @ real.T
    measures = {a: OnQuery(matched(folder/(a+'.npz'), hashes[a], ids), real, rr) for a in names}
    if any(abs(measures[a](np.arange(len(rows)))['fid'] - choice['five_probe_fid128'][a]) > 1e-7 for a in names):
        raise ValueError('Five-arm training FIDs do not reproduce')
    categories = sorted({r['category'] for r in rows})
    buckets = [np.array([i for i,r in enumerate(rows) if r['category'] == cat]) for cat in categories]
    if len(buckets) != 10 or min(map(len,buckets)) < max(SIZES)//10:
        raise ValueError('Search panels require ten categories with sufficient images')
    rng = np.random.default_rng(SEED)
    outcomes = {n: [] for n in SIZES}
    five, local = (choice['roles'][k] for k in ('five_fid','local'))
    for _ in range(REPEATS):
        order = [rng.permutation(bucket) for bucket in buckets]
        for n in SIZES:
            pick = np.concatenate([b[:n//10] for b in order])
            scores = {a: measures[a](pick)['fid'] for a in names}
            outcomes[n].append(dict(rows=objhash(pick.tolist()), selected=min(names,key=scores.get),
                                    fid_minus_local=scores[five]-scores[local]))
    budgets = {}
    for n, trials in outcomes.items():
        ds = [t['fid_minus_local'] for t in trials]
        budgets[str(n)] = dict(wins=dict(Counter(t['selected'] for t in trials)),
                               lower_than_local=sum(v < 0 for v in ds), median_difference=float(np.median(ds)),
                               difference_q10_q90=np.quantile(ds,[.1,.9]).tolist(), draws_sha256=objhash(trials))
    result = dict(selection_sha256=digest(OUT/'selection.json'), features_sha256=hashes, script_sha256=digest(Path(__file__)),
                  repeats=REPEATS, rng='numpy PCG64', seed=SEED, stratification='equal per category without replacement, nested within draw',
                  objective='matched clean image FID, argmin of five prespecified native configurations',
                  budgets=budgets, full_scores=choice['five_probe_fid128'], full_selection=five, local_selection=local)
    record(OUT/'search_budget_audit.json',result,immutable=True)
    return result


def report():
    budget = trial.read(OUT/'search_budget_audit.json')
    choice = trial.read(OUT/'selection.json')
    local = trial.read(OUT/'local_selection.json')
    measured = trial.read(OUT/'confirmation.json')
    completion = trial.read(OUT/'completion.json')
    rows = trial.read(PARENT/'confirm400.json')
    timing = OUT/'timing'
    arms = list(dict.fromkeys(choice['roles'].values()))
    clock = trial.read(timing/'latency.json')
    validate_timing(clock,arms,rows,digest(timing/'execution.json'),timing_order(rows,arms))
    if (measured['n'] != 400 or completion['status'] != 'measured'
            or completion['confirmation_sha256'] != digest(OUT/'confirmation.json')
            or measured['selection_sha256'] != budget['selection_sha256'] or digest(OUT/'selection.json') != budget['selection_sha256']
            or measured['latency_sha256'] != digest(timing/'latency.json')
            or choice['local_selection_sha256'] != digest(OUT/'local_selection.json')
            or choice['parent_selection_sha256'] != digest(PARENT/'selection.json') or measured['roles'] != choice['roles']):
        raise ValueError('Changed optimizer, confirmation, or timing receipt')
    out = ['# SANA 的局部误差与生成图 FID 选参对照', '',
           '五组原生 rank32 权重共享同一套校准修正。局部目标用 250 条文本计算 40 个文本 K/V 投影的层归一化 MSE。图像目标用每组 128 张普通部署图像计算与匹配 MJHQ 参考之间的 FID。两种选择均在独立 400 条提示词出分前冻结。','',
           '| 选择依据 | K 增益 | V 增益 | 局部 MSE | 搜索 FID128 | 独立 FID400 | 中位秒/图 | 选参所需生成图 |',
           '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    ids = [r['id'] for r in rows]
    real = matched(PARENT/'confirm400/features/reference.npz',trial.read(PARENT/'confirmation.json')['feature_sha256']['reference'],ids)
    fs = {}
    for role,label in [('baseline','原生 SVD32'),('local','最小局部 MSE'),('five_fid','最小生成图 FID')]:
        a = choice['roles'][role]
        pf = measured['features'][role]
        fs[role] = matched(trial.parent.ROOT/pf['feature'],pf['sha256'],ids)
        score = fid_terms(fs[role],real)['fid']
        if abs(score-measured['scores'][role]['fid'])>1e-7 or measured['median_seconds'][role]!=clock['median_seconds'][a]:
            raise ValueError('Independent FID or median latency failed to reproduce')
        gains = [int(z[1:])/4 for z in a.split('_')]
        cost = choice['optimizer_generated_images'].get(role,0)
        out.append(f"| {label} | {gains[0]:g} | {gains[1]:g} | {local['local_scores'][a]:.4f} | {choice['search_scores'][role]['fid']:.4f} | {score:.4f} | {measured['median_seconds'][role]:.4f} | {cost} |")
    out += ['', '400 图上的配对差值使用相同提示词、种子及真实参考，区间取十组类别均衡删除的 t(9) 敏感性估计。','']
    for a,b,label in [('five_fid','baseline','FID 选择减原生 SVD32'),('local','baseline','局部选择减原生 SVD32'),('adaptive','local','FID 选择减局部选择')]:
        aa = 'five_fid' if a=='adaptive' else a
        obs = trial.parent.paired_estimates(fs[aa],fs[b],real,trial.parent.groups(rows))
        stored = measured['contrasts'][a+'_minus_'+b]
        delta = obs['full']['delta']['fid']
        interval = obs['intervals']['fid']['approximate_t95']
        if (abs(delta-stored['full']['delta']['fid'])>1e-7
                or not np.allclose(interval,stored['intervals']['fid']['approximate_t95'],rtol=0,atol=1e-7)):
            raise ValueError('Independent paired comparison failed to reproduce')
        out.append(f"- {label}为 {delta:+.4f}，95% 区间 [{interval[0]:+.4f}, {interval[1]:+.4f}]。")
    out += ['', '每个部署先预热三次，再交错测十次。生成图成本只计为选参额外生成的图像。两种方法共享拟合权重的成本。','',
            '## 搜索结果对提示词数量的敏感性','','从已完成的 128 图搜索面板中，每个类别等量抽样，重复 128 次。下表是同一批已观测图像内的选择频数。重复抽样之间有重叠。','',
            '| 每配置提示词数 | 五配置总图数 | 选中完整面板 FID 赢家的次数 | 两个冻结选择中 FID 赢家得分较低的次数 |',
            '| ---: | ---: | ---: | ---: |']
    for n,stats in budget['budgets'].items():
        out.append(f"| {n} | {int(n)*5} | {stats['wins'].get(budget['full_selection'],0)} / {REPEATS} | {stats['lower_than_local']} / {REPEATS} |")
    out += ['', '[冻结选择](selection.json) · [独立 FID 和时延](confirmation.json) · [抽样统计](search_budget_audit.json) · [复算代码](../../../scripts/fid_research/sana_objective_comparison.py)']
    atomic_write_text(OUT/'report.md','\n'.join(out)+'\n')


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('audit','report'))
    if cli.parse_args().stage=='audit':
        audit()
    else:
        report()
