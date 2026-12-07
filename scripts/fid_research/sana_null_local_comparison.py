"""Compare two frozen selectors on the same four SANA V weights and the same matched images."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

import sana_null_value_fid as fid
from atomic_metadata import atomic_write_text
from sana_depth_confirm import require, verify_numbers

OUT = fid.OUT / 'local_comparison400'
PROTOCOL_SHA = '201a5a42f0ede305f7d2addce553e7f9b796c64e962117ba1f46bdbce47e9701'
read, digest = fid.read, fid.digest
ROLES = fid.ROLES


def prepare():
    path = OUT/'protocol.json'
    require(digest(path) == PROTOCOL_SHA, 'Changed frozen local comparison protocol')
    plan = read(path)
    require(plan['roles'] == list(ROLES) and not plan['scoring_begun'] and
            all(digest(fid.ROOT/k) == v for k,v in plan['source_sha256'].items()), 'Changed frozen local sources')
    spec = read(fid.OUT/'fid_protocol.json')
    local = read(fid.OUT/'attention/results.json')
    mapping = {r: ('original' if r == 'parent' else r) for r in ROLES}
    packed = read(fid.OUT/'attention/design.json')
    require(local['design_sha256'] == digest(fid.OUT/'attention/design.json') and
            local['per_step_sha256'] == digest(fid.OUT/'attention/per_step.npz') and
            plan['physical_sha256'] == spec['physical_sha256'] == {r:packed['packed_kv_sha256'][a] for r,a in mapping.items()}
            and len(set(plan['physical_sha256'].values())) == 4 and spec['roles'] == plan['roles'] and
            plan['proxy_scores'] == {r:local['scores'][a]['mean']['local_cfg'] for r,a in mapping.items()},
            'Physical weights or local scores differ from preregistration')
    with np.load(fid.OUT/'attention/per_step.npz',allow_pickle=False) as data:
        values = data['local_cfg']
        require(values.shape == (4,20,8,20) and packed['arms'] == list(mapping.values()), 'Wrong local MSE axes')
        np.testing.assert_allclose(values.mean(axis=(1,2,3)), [plan['proxy_scores'][r] for r in ROLES], rtol=1e-13,atol=0)
    require(min(ROLES, key=plan['proxy_scores'].__getitem__) == plan['local_select'], 'Frozen proxy winner drifted')
    impl = dict(protocol_sha256=PROTOCOL_SHA, sources={p.name:digest(p) for p in
                (Path(__file__),Path(fid.__file__),Path(fid.inherited.__file__),Path(fid.parent.__file__),
                 Path(__file__).with_name('pixart_kv_fid_search.py'),Path(__file__).with_name('pixart_last_step_paired2000.py'))})
    dest = OUT/'implementation.json'
    fid.publish(dest,impl,replay=dest.exists())
    return plan


def ranking(proxy, scores):
    require(set(proxy) == set(scores) == set(ROLES), 'All four physical weights must enter both rankings')
    x, y = (np.asarray([source[a] for a in ROLES], dtype=float) for source in (proxy, scores))
    require(np.isfinite(x).all() and np.isfinite(y).all(), 'Nonfinite selector objective')
    rx, ry = rankdata(x), rankdata(y)
    rho = float(np.corrcoef(rx,ry)[0,1]) if np.ptp(rx) and np.ptp(ry) else None
    return {r:{'local_mse':float(x[i]), 'fid128':float(y[i]), 'local_rank':float(rx[i]), 'fid_rank':float(ry[i])}
            for i,r in enumerate(ROLES)}, rho


def select(plan):
    path = fid.OUT/'selection.json'
    if not path.is_file():
        raise FileNotFoundError('Waiting for the published FID128 selection: ' + str(path))
    fid.execute('search')  # Archived search, model, scorer, image/feature pairs and winner replayed on CPU.
    parent = read(path)
    require(parent['n'] == 128 and parent['protocol_sha256'] == digest(fid.OUT/'fid_protocol.json') and
            parent['physical'] == plan['physical_sha256'] and parent['selected'] == fid.choose(parent['scores'])
            and (parent['new_quality_images'], parent['reused_quality_images']) == (384,128), 'Unbound search scores')
    table,rho = ranking(plan['proxy_scores'], {r:s['fid'] for r,s in parent['scores'].items()})
    chosen = {'fid':parent['selected'], 'local':plan['local_select']}
    frozen = dict(n=128, protocol_sha256=PROTOCOL_SHA, implementation_sha256=digest(OUT/'implementation.json'),
                  source_selection_sha256=digest(path), roles=chosen, ids={r:parent['physical'][a] for r,a in chosen.items()},
                  scores=table, spearman=rho, parent_source=parent['parent_source'], search_evidence=parent['report'],
                  work=dict(local_images=0, local_teacher_trajectories=8, fid_new_images=384,fid_reused_images=128))
    result = OUT/'selection.json'
    frozen = fid.publish(result,frozen,replay=result.exists(),numeric=('scores',))
    lines = ['# SANA 同四组 V 权重的两种选参指标', '',
             '四种权重共享由 FID128 选中的 K。局部指标来自八条固定教师轨迹的假设性 CFG 4.5 注意力误差。图像指标来自相同的 128 条提示词与匹配的 MJHQ 真实图。', '',
             '| V 权重 | 局部均方误差 | 局部排名 | 实测 FID128 | FID 排名 |','| --- | ---: | ---: | ---: | ---: |']
    for arm, v in table.items():
        lines.append(f"| {arm} | {v['local_mse']:.10f} | {v['local_rank']:g} | {v['fid128']:.5f} | {v['fid_rank']:g} |")
    rho_text = '无定义' if rho is None else f'{rho:.3f}'
    lines.extend(['',f"局部指标选择 **{chosen['local']}**，FID128 选择 **{chosen['fid']}**。四点的描述性 Spearman 相关系数为 {rho_text}。共同拟合使用 250 条文本，局部排名使用八条已有教师轨迹。FID 排名复用 128 张父配置图像，新增 384 张普通 20 步图像。独立比较使用预注册的 400 条提示词，已发布的搜索分数不参与其统计。", '',
                  '[预注册](protocol.json) · [已核验的选参与来源](selection.json) · [局部注意力诊断](../attention/report.md)'])
    atomic_write_text(OUT/'search.md', '\n'.join(lines)+'\n')
    return frozen


def route(roles, physical):
    winner, local = roles['fid'], roles['local']
    alias = physical[winner] == physical[local]
    donor_arms = list(dict.fromkeys(['parent',winner]))
    available = {physical[a]:a for a in donor_arms}
    return donor_arms, available.get(physical[local]), [] if alias else [winner,local]


def confirm(plan, chosen, verify):
    done_file = fid.OUT/'completion.json'
    if not done_file.is_file():
        raise FileNotFoundError('Waiting for ordinary parent FID400 completion: ' + str(done_file))
    depth_gate = fid.depth.OUT/'line_selection.json'
    require(depth_gate.is_file(), 'Both selectors must be frozen before using the shared FID400 manifest')
    if verify and not (OUT/'completion.json').is_file():
        raise FileNotFoundError(OUT/'completion.json')
    fid.execute('verify')  # Authenticate search, donor, all PNGs, FIDs, latency and parent completion.
    _, rows, proposals, impl, banks, spec, _ = fid.register()
    done = read(done_file)
    scores = read(fid.OUT/'confirmation.json')
    donor = fid.OUT/'confirm400'
    ex = read(donor/'execution.json')
    winner, local = chosen['roles']['fid'], chosen['roles']['local']
    donor_arms, source, timed = route(chosen['roles'],plan['physical_sha256'])
    require(done['status'] == 'measured' and done['n'] == len(rows) == 400 and done['selected'] == winner
            and done['confirmation_sha256'] == digest(fid.OUT/'confirmation.json') and
            done['selection_sha256'] == chosen['source_selection_sha256'] and ex['arms'] == donor_arms and
            ex['physical'] == {a:plan['physical_sha256'][a] for a in donor_arms}, 'Wrong ordinary FID400 donor')
    run = digest(donor/'execution.json')
    donor_features, report = fid.parent.measure(donor,rows,donor_arms,run,spec['scorer'],None)
    fid.inherited.matches(report,scores)
    ref = donor_features['reference']
    evidence = {role:dict(folder=str(donor.relative_to(fid.ROOT)), key=arm, run=run,
                          sha256=report['feature_sha256'][arm], reference_sha256=report['feature_sha256']['reference'])
                for role,arm in [('fid',winner),('local',source)] if arm is not None}
    binding = {k:ex[k] for k in ('gpu','references_sha256','embeddings_sha256')}
    identity = dict(**binding, source_run=run, source_completion_sha256=digest(done_file), depth_selection_sha256=digest(depth_gate),
                    selection_sha256=digest(OUT/'selection.json'), protocol_sha256=PROTOCOL_SHA, physical=chosen['ids'],
                    ordered_rows_sha256=fid.objhash(rows), groups_sha256=spec['groups_sha256'], scorer=spec['scorer'])
    extra, clock = OUT/'local400', OUT/'timing'
    deploy = None
    try:
        if timed and not verify and not (OUT/'completion.json').is_file():
            fid.inherited.device_binding('confirm',rows,binding)
            deploy = fid.Deployment(proposals,impl,banks,timed)
        if source is None:
            exfile = extra/'execution.json'
            fid.publish(exfile,dict(**identity, arms=[local]),replay=verify or exfile.exists())
            extra_banks, measured = fid.parent.measure(extra,rows,[local],digest(exfile),spec['scorer'],deploy)
            require(np.array_equal(extra_banks['reference'],ref), 'Different real Inception rows')
            local_features = extra_banks[local]
            evidence['local'] = dict(folder=str(extra.relative_to(fid.ROOT)),key=local,run=digest(exfile),
                                     sha256=measured['feature_sha256'][local],reference_sha256=measured['feature_sha256']['reference'])
        else:
            local_features = donor_features[source]
        if timed:
            exfile = clock/'execution.json'
            fid.publish(exfile,dict(**identity,arms=timed),replay=verify or exfile.exists())
            path = clock/'latency.json'
            require(deploy is not None or path.is_file(),'Missing frozen fresh timing')
            seconds = fid.parent.benchmark(clock,deploy,rows,timed,digest(exfile))
        else:
            path = donor/'latency.json'
            seconds = scores['median_seconds']
    finally:
        if deploy is not None:
            deploy.activate('parent')
    right = local if source is None or timed else source
    groups = fid.parent.groups(rows)
    require(fid.objhash(groups.tolist()) == spec['groups_sha256'], 'Wrong ten paired delete groups')
    contrast = fid.parent.paired_estimates(donor_features[winner],local_features,ref,groups)
    verify_numbers(contrast['full']['candidate'], report['scores'][winner])
    if source is not None:
        verify_numbers(contrast['full']['original'], report['scores'][source])
    work = dict(new_quality_images=400 if source is None else 0,
                reused_quality_images=400*(len({winner,source}) if source is not None else 1),
                donor_quality_images=done['new_quality_images'], new_timing_calls=13*len(timed),
                reused_timing_calls=0 if timed else 13)
    value = dict(n=400,physical_alias=not timed, roles=chosen['roles'], **identity, evidence=evidence,
                 contrast_fid_minus_local=contrast, median_seconds={'fid':seconds[winner],'local':seconds[right]},
                 latency_source=str(path.relative_to(fid.ROOT)),latency_sha256=digest(path), work=work)
    path_result = OUT/'confirmation.json'
    published = fid.publish(path_result,value,replay=verify or path_result.exists(),numeric=('contrast_fid_minus_local',))
    lo,hi = contrast['intervals']['fid']['approximate_t95']
    lines = ['# 两种选择在独立 400 条提示词上的比较','',
             '| 选择依据 | V 权重 | 留出 FID400 | 中位秒/图 |','| --- | --- | ---: | ---: |',
             f"| 生成图 FID128 | {winner} | {contrast['full']['candidate']['fid']:.5f} | {seconds[winner]:.5f} |",
             f"| 局部 CFG 4.5 误差 | {local} | {contrast['full']['original']['fid']:.5f} | {seconds[right]:.5f} |",'',
             f"FID 选择减去局部选择的差为 {contrast['full']['delta']['fid']:+.5f}，十个类别平衡删除组给出的配对近似 95% 区间为 [{lo:+.5f}, {hi:+.5f}]。",
             ('两种选择的物理权重完全相同，复用同一组图像、特征与计时。' if not timed else
              '两种选择使用不同的物理权重，延迟来自同一轮交错测量，每种权重预热三次、计时十次。'),
             f"本次比较新增 {work['new_quality_images']} 张质量评估图像和 {work['new_timing_calls']} 次计时阶段调用。",'',
             '[逐组配对与来源](confirmation.json) · [FID128 选参](search.md)']
    atomic_write_text(OUT/'confirmation.md','\n'.join(lines)+'\n')
    result = dict(status='measured',n=400,physical_alias=not timed,confirmation_sha256=digest(path_result),
                  selection_sha256=identity['selection_sha256'],work=work)
    path_done = OUT/'completion.json'
    fid.publish(path_done,result,replay=verify or path_done.exists())
    return published


def main(stage):
    plan = prepare()
    if stage == 'prepare':
        return
    chosen = select(plan)
    if stage != 'select':
        return confirm(plan,chosen,stage=='verify')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['prepare','select','confirm','verify'])
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    args = cli.parse_args()
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main(args.stage)
