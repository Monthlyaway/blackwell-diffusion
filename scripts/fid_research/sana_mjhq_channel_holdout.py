"""Confirm the MJHQ-FID120 terminal-channel winner on 400 ordinary SANA deployments."""
import argparse
from contextlib import nullcontext
import fcntl
import inspect
import math
from pathlib import Path

from atomic_metadata import atomic_write_text
from blackwell_quant.research.sana_terminal_channel import SanaTerminalChannelScheduler
from blackwell_quant.runtime import pipeline_class
from pixart_scope_baselines400 import validate_timing
import sana_blend_image_holdout as observed
import sana_mjhq_channel_holdout_deploy as deploy
import sana_mjhq_channel_optimizer as opt
from sana_mjhq_channel_holdout_protocol import ARMS, OUT, ROOT, cap, cfg, digest, freeze, head, read, register, require, study
from verify_deployment_table import gaussian_fid


def implementation(spec):
    files = [Path(__file__), Path(deploy.__file__), Path(observed.__file__), Path(cfg.__file__)]
    functions = (SanaTerminalChannelScheduler, SanaTerminalChannelScheduler.__base__, deploy.Deployment.__base__,
                 pipeline_class('sana'), head.stock.load_public, head.panels.embeddings, head.orders,
                 cap.midpoint.prepare_device, study.measure, study.benchmark, study.generate_one,
                 validate_timing, study.groups, study.fid_terms, head.confidence, head.store_result, gaussian_fid)
    files.extend(Path(inspect.getfile(inspect.unwrap(f))) for f in functions)
    require(spec['pipeline_sha256']==digest(Path(inspect.getfile(pipeline_class('sana'))))
            and spec['wheel']==head.fit.cap.repeat.wheel() and spec['stock_transformer']==head.stock.release_identity()
            and spec['scorer']==study.policy() and spec['encoder']==head.panels.encoder()['sha256']
            and all(digest(ROOT/p)==h for p,h in spec['bf16_and_shared_assets'].items()),
            'Changed released native model, BF16/shared files, wheels, cached encoder, pipeline or scorer')
    path = OUT/'holdout_implementation.json'
    if not path.is_file():
        require(not (OUT/'confirm').exists() and not (OUT/'holdout_completion.json').exists(),
                'Freeze implementation before starting confirmation')
    freeze(path,dict(protocol=digest(OUT/'holdout_protocol.json'), source_sha256={
        str(p.resolve().relative_to(ROOT)):digest(p) for p in files}))
    return digest(path)


def chosen(spec, *, verify):
    selection = OUT/'selection.json'
    marker = OUT/'selection.verified.sha256'
    require(marker.is_file() and marker.read_text().split()==[digest(selection),str(selection.relative_to(ROOT))],
            'Missing verified image-FID120 selection')
    if verify:
        opt.select(cap,read(OUT/'train120.json'),verify_only=True)
    choice, proposals = read(selection), read(OUT/'proposals.json')
    origin = digest(OUT/'optimizer_protocol.json')
    require(origin==spec['optimizer_sha256']==choice['protocol_sha256']==proposals['protocol'] and
            choice['proposals_sha256']==digest(OUT/'proposals.json') and
            choice['stock_sha256']==proposals['stock']==digest(OUT/'stock_fid.json') and
            choice['count']==choice['native_prefix_count']==spec['train_n']==120,
            'Image-FID120 decision belongs to another optimizer, gradient, or training panel')
    regen = opt.proposals(proposals['per_prompt'])
    physical = regen['arms']
    scores = choice['scores']
    require(len(proposals['per_prompt'])==120 and all(proposals[k]==v for k,v in regen.items())
            and choice['roles']==regen['roles'] and set(scores)==set(choice['feature_sha256'])==set(physical)
            and all(math.isfinite(v) for v in scores.values())
            and choice['candidate_decodes']==120*(len(physical)-1), 'Invalid fitted candidates or FID table')
    winner = min(physical,key=scores.__getitem__)
    require(choice['selected']==winner and choice['gains']==physical[winner], 'Different FID120 winner or gains')
    return choice


def roles_for(choice):
    gains = choice['gains']
    require(len(gains)==32 and all(math.isfinite(v) for v in gains) and
            ((choice['selected']=='stock') == (not any(gains))), 'Inconsistent selected gain vector')
    if choice['selected']=='stock':
        return {}
    return {a:(a.split('_')[0],list(gains) if a.endswith('_selected') else [0.]*32) for a in ARMS}


def decision(fids, seconds, bound):
    require(set(fids)==set(seconds)==set(ARMS) and all(math.isfinite(f) for f in fids.values())
            and all(math.isfinite(t) and t>0 for t in seconds.values()), 'Invalid confirmation FIDs or clocks')
    ratios = {b:seconds[b+'_selected']/seconds[b+'_stock'] for b in ('native','bf16')}
    faster = {role:seconds['bf16_'+role]/seconds['native_'+role] for role in ('selected','stock')}
    better = fids['native_selected'] < fids['native_stock']
    within = ratios['native'] <= bound
    return dict(promoted=better and within, lower_native_fid=better, within_native_latency_bound=within,
                native_latency_bound=bound, timing_ratio=ratios, native_speedup=faster)


def measured(rows,spec,roles,origin,*,replay):
    folder = OUT/'confirm'
    clock = folder/'latency.json'
    execution = folder/'execution.json'
    if replay:
        require(clock.is_file() and execution.is_file(), 'Missing ordinary holdout execution or measured latency')
    else:
        cap.midpoint.prepare_device()
    embeds = head.panels.embeddings(rows,encode=not replay)
    freeze(execution,dict(**origin,roles={a:list(v) for a,v in roles.items()},embeddings_sha256=embeds,
                          rows_sha256=spec['confirm']['ordered_rows_sha256'],scorer=spec['scorer'],
                          references_sha256=spec['confirm']['references_sha256'],order_sha256=spec['order_sha256']))
    run = digest(execution)
    live = None if replay else deploy.Deployment(roles,spec)
    try:
        observer = None if replay else observed.ObservedImages(live,folder,run)
        banks, ordinary = study.measure(folder,rows,ARMS,run,spec['scorer'],observer)
        require(ordinary['order_sha256']==spec['order_sha256'] and ordinary['n']==len(rows),
                'Changed ordinary holdout order or count')
        traces = {a:deploy.expected_trace(spec,role) for a,role in roles.items()}
        calls = observed.observations(folder,rows,traces,run,[])
        with nullcontext() if replay else live.timing():
            seconds = study.benchmark(folder,live,rows,ARMS,run)
    finally:
        if live is not None:
            live.restore()
    stats = cfg.confirm_stats(banks,study.groups(rows))
    stats['primary'] = 'native_selected_minus_stock'
    independent = {a:gaussian_fid(banks[a],banks['reference']) for a in ARMS}
    head.verify_numbers(stats['fids'],independent)
    head.verify_numbers(stats['fids'],{a:ordinary['scores'][a]['fid'] for a in ARMS})
    return dict(**stats,**decision(stats['fids'],seconds,spec['latency_bound']),ordinary=ordinary,
                independent_fid=independent,execution_sha256=run,observed_calls=calls,median_seconds=seconds,
                latency_sha256=digest(clock),groups_sha256=spec['confirm']['groups_sha256'])


def report_text(result):
    lines = ['# SANA 末步通道系数的普通部署确认','',
             f"原生 NVFP4 在 120 条 MJHQ 提示上的实测图像 FID 选中 `{result['selected']}`，FID120 为 {result['fit_fid']:.8f}。",'']
    if result['status']=='stock_selected':
        lines.append('原始零更新获得最低拟合 FID。根据登记规则，确认阶段生成 0 张图，执行 0 次预热和计时，未晋级。')
    else:
        lines += ['四组普通 20 步部署共用 400 条提示、随机种子和同序的真实 JPEG。','',
                  '| 部署 | 图像 FID400 | 单图耗时中位数（秒） |',
                  '| --- | ---: | ---: |']
        lines.extend(f"| {a} | {result['fids'][a]:.8f} | {result['median_seconds'][a]:.6f} |" for a in ARMS)
        lines += ['','| 配对比较 | ΔFID400 | 删除组 t 区间（95%） |','| --- | ---: | --- |']
        for k in ('native_selected_minus_stock','bf16_selected_minus_stock','quantization_interaction'):
            c=result['contrasts'][k]
            label = {'native_selected_minus_stock':'NVFP4 选中更新减去原始更新',
                     'bf16_selected_minus_stock':'BF16 选中更新减去原始更新',
                     'quantization_interaction':'两种更新效应之差（NVFP4 减去 BF16）'}[k]
            lines.append(f"| {label} | {c['value']:+.8f} | [{c['t95'][0]:+.8f}, {c['t95'][1]:+.8f}] |")
        lines += ['', '十次删除各从每类移除四条相同提示，四组生成特征和真实特征均使用对应行。',
                  '此前的 SANA 研究用过这 400 条提示。本次四组图像与计时均重新生成。', '',
                  f"更新后与原始配置的耗时比在 NVFP4 上为 {result['timing_ratio']['native']:.6f}×，"
                  f"在 BF16 上为 {result['timing_ratio']['bf16']:.6f}×。",
                  f"以 BF16 同配置耗时为基准，NVFP4 在原始配置加速 {result['native_speedup']['stock']:.6f}×，"
                  f"在选中更新配置加速 {result['native_speedup']['selected']:.6f}×。",
                  '', '满足预登记的晋级条件。' if result['promoted'] else '未满足预登记的晋级条件。']
    return '\n'.join(lines)+'\n'


def run(stage):
    result_path = OUT/'holdout_result.json'
    end = OUT/'holdout_completion.json'
    report = OUT/'holdout_report.md'
    if stage=='verify':
        require(all(p.is_file() for p in (result_path,end,report,OUT/'holdout_implementation.json')),
                'Missing completed holdout receipts or report')
    rows,spec = register()
    impl = implementation(spec)
    if stage=='prepare':
        return
    choice = chosen(spec,verify=stage=='verify')
    roles = roles_for(choice)
    origin = dict(protocol_sha256=digest(OUT/'holdout_protocol.json'),implementation_sha256=impl,
                  optimizer_sha256=spec['optimizer_sha256'],selection_sha256=digest(OUT/'selection.json'))
    identity = dict(**origin,selected=choice['selected'],gains=choice['gains'],fit_fid=choice['scores'][choice['selected']])
    if not roles:
        require(not (OUT/'confirm').exists(), 'Stock selection should have zero holdout generation and clock calls')
        result = dict(**identity,status='stock_selected',promoted=False,n=0,new_quality_images=0,warmups=0,timed_calls=0)
    else:
        data = measured(rows,spec,roles,origin,replay=end.exists() or stage=='verify')
        result = dict(**identity,**data,status='measured',n=len(rows),new_quality_images=len(rows)*len(roles),
                      warmups=3*len(roles),timed_calls=10*len(roles))
    head.store_result(result_path,result)
    stored = read(result_path)
    body = report_text(stored)
    if report.is_file():
        require(report.read_text()==body, 'Published report differs from frozen confirmation')
    else:
        atomic_write_text(report,body)
    freeze(end,dict(**origin,status=result['status'],promoted=result['promoted'],new_quality_images=result['new_quality_images'],
                    result_sha256=digest(result_path),report_sha256=digest(report)))
    if stage=='verify':
        atomic_write_text(OUT/'holdout.verified.sha256',digest(end)+'  '+str(end.relative_to(ROOT))+'\n')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','confirm','verify'))
    stage = cli.parse_args().stage
    with (OUT/'.holdout.lock').open('a+b') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        run(stage)
