"""Conditional MJHQ5000 measurement for the SANA channel policy selected by native image FID120."""
import argparse
from collections import Counter
import csv
import fcntl
from io import StringIO
from pathlib import Path
from statistics import median

import numpy as np

from atomic_metadata import atomic_write_text
from search_gains import record
from publish_sana_exact_bias import release_source
import sana_mjhq_channel_holdout as holdout
from sana_masked_kv_final5000 import estimates
import sana_public_velocity_final5000 as reference
from verify_deployment_table import verify as verify_point

ROOT, TRAIN = holdout.ROOT, holdout.OUT
OUT = TRAIN.parent/'mjhq_channel_gradient_final5000_v1'
DONOR = reference.archived.public.OUT
GATE = 'c0bc2e7c654722733568be933d7e88fe1f9942034fa094f34d5e24a345025cbf'
IMPL = '26d15d50ed59fd43015dfb8382d7ac437255e113487694d0c0bc96ba24b26ffc'
ARMS = ('stock','selected')
read, digest, freeze, require = holdout.read, holdout.digest, holdout.freeze, holdout.require
head, study = holdout.head, holdout.study
rel = lambda p:str(p.relative_to(ROOT))


def prepare():
    gate = read(OUT/'gate.json')
    require(digest(OUT/'gate.json')==GATE and all(digest(ROOT/p)==h for p,h in gate['source_sha256'].items()),
            'Changed prospective final allocation')
    spec = read(TRAIN/'holdout_protocol.json')
    public = read(reference.OUT/'protocol.json')
    require(digest(TRAIN/'holdout_implementation.json')==IMPL and
            all(digest(ROOT/p)==h for p,h in read(TRAIN/'holdout_implementation.json')['source_sha256'].items()),
            'Changed holdout implementation')
    require(spec['latency_bound']==1.05 and spec['stock_transformer']==public['physical']['released']
            and spec['settings']==public['settings'] and spec['tf32']==public['gen_tf32']
            and spec['wheel']==public['wheel'] and spec['scorer']==public['scorer'], 'Incompatible native protocol')
    rows=reference.final_rows()
    panel=public['panel']
    groups=study.groups(rows)
    require(panel['n']==len(rows)==5000 and panel['ordered_rows_sha256']==study.objhash(rows)
            and digest(ROOT/panel['manifest'])==panel['manifest_sha256'] and
            public['group_assignments_sha256']==study.objhash(groups.tolist()) and
            all(sorted(Counter(r['category'] for r,g in zip(rows,groups,strict=True) if g==i).values())==[50]*10
                for i in range(10)) and all(v==0 for item in spec['disjoint'].values() for v in item.values()),
            'Changed MJHQ terminal population or deletion groups')
    final_ids=head.panels.identities(rows,[])
    for p,h in [(TRAIN/'train120.json',spec['train120_sha256']), (ROOT/spec['manifest'],spec['confirm']['manifest_sha256'])]:
        require(digest(p)==h,'Changed earlier panel')
        head.panels.no_overlap(final_ids,head.panels.identities(read(p),[]),str(p))
    plan={k:public[k] for k in ('panel','stock_protocol_sha256','stock_decision_sha256','physical','wheel','settings',
                  'gen_tf32','reference_sha256','common_protocol_sha256','group_assignments_sha256','gpu','scorer')}
    files=[Path(__file__),Path(holdout.__file__),Path(holdout.deploy.__file__),Path(holdout.observed.__file__),
           Path(reference.archived.__file__),Path(verify_point.__code__.co_filename),Path(release_source.__code__.co_filename),
           Path(estimates.__code__.co_filename),Path(reference.validate_timing.__code__.co_filename)]
    plan.update(gate=GATE,holdout_protocol=digest(TRAIN/'holdout_protocol.json'),holdout_implementation=IMPL,
                timing_order=study.objhash(reference.timing_order(rows,list(ARMS))),source_sha256={rel(p):digest(p) for p in files})
    freeze(OUT/'protocol.json',plan)
    return rows,spec,plan


def eligibility(choice, result):
    roles=holdout.roles_for(choice)
    require(result['selected']==choice['selected'] and result['gains']==choice['gains'] and
            result['fit_fid']==choice['scores'][choice['selected']], 'Different FID120 winner')
    if not roles:
        require(result['status']=='stock_selected' and result['promoted'] is False and
                all(result[k]==0 for k in ('n','new_quality_images','warmups','timed_calls')), 'Invalid stock-winner outcome')
        return dict(promote=False,reason='stock_selected',holdout_delta=None,holdout_ratio=None)
    require(result['status']=='measured' and (result['n'],result['new_quality_images'],result['warmups'],result['timed_calls'])
            ==(400,1600,12,40), 'Incomplete ordinary four-arm holdout')
    fids,seconds=result['fids'],result['median_seconds']
    check=holdout.decision(fids,seconds,1.05)
    delta=fids['native_selected']-fids['native_stock']
    require(all(result[k]==v for k,v in check.items()) and
            abs(result['contrasts']['native_selected_minus_stock']['value']-delta)<1e-7,
            'Holdout contrast or gate differs from its native FID and paired time')
    reason='advanced' if check['promoted'] else 'fid400' if not check['lower_native_fid'] else 'latency400'
    return dict(promote=check['promoted'],reason=reason,holdout_delta=delta,holdout_ratio=check['timing_ratio']['native'])


def decision(spec):
    end=TRAIN/'holdout_completion.json'
    require((TRAIN/'holdout.verified.sha256').read_text().split()==[digest(end),rel(end)],'Unverified holdout')
    choice=holdout.chosen(spec,verify=False)
    result,done=read(TRAIN/'holdout_result.json'),read(end)
    origin=dict(protocol_sha256=digest(TRAIN/'holdout_protocol.json'),implementation_sha256=IMPL,
                optimizer_sha256=spec['optimizer_sha256'],selection_sha256=digest(TRAIN/'selection.json'))
    require(all(result[k]==done[k]==v for k,v in origin.items()) and done['result_sha256']==digest(TRAIN/'holdout_result.json')
            and done['report_sha256']==digest(TRAIN/'holdout_report.md')
            and all(result[k]==done[k] for k in ('status','promoted','new_quality_images')), 'Different upstream result')
    route=eligibility(choice,result)
    if result['status']=='measured':
        require(digest(TRAIN/'confirm/latency.json')==result['latency_sha256'] and
                result['median_seconds']==read(TRAIN/'confirm/latency.json')['median_seconds'], 'Different holdout clock')
    frozen=dict(**route,selected=choice['selected'],gains=choice['gains'],fit_fid=result['fit_fid'],
                holdout_completion=digest(end),holdout_result=done['result_sha256'],protocol=digest(OUT/'protocol.json'))
    freeze(OUT/'decision.json',frozen)
    return frozen,result


def native_roles(route):
    return {'stock':('native',[0.]*32),'selected':('native',route['gains'])}


def quality(rows,spec,plan,route,hold,*,replay):
    if replay:
        require((OUT/'quality.json').is_file(), 'Missing measured final quality')
    stock,real,donor=reference.archived.released(rows,plan)
    embeddings=head.panels.embeddings(rows,encode=False)
    require(embeddings==donor['embeddings_sha256'],'Embeddings do not match the source native panel')
    role=native_roles(route)['selected']
    expected={'selected':holdout.deploy.expected_trace(spec,role)}
    ex=OUT/'execution.json'
    freeze(ex,dict(protocol=digest(OUT/'protocol.json'),decision=digest(OUT/'decision.json'),
                   embeddings=embeddings,stock_completion=donor['stock_completion_sha256'],
                   selected=route['selected'],gains=route['gains'],trace=study.objhash(expected)))
    run=digest(ex)
    live=None
    if not replay:
        require(holdout.implementation(spec)==IMPL, 'Changed native weights, wheels, scorer or holdout deployment')
        holdout.cap.midpoint.prepare_device()
        live=holdout.deploy.Deployment({'selected':role},spec)
    folder=OUT/'ordinary'
    try:
        observed=None if replay else holdout.observed.ObservedImages(live,folder,run)
        banks,ordinary=study.measure(folder,rows,['selected'],run,spec['scorer'],observed)
    finally:
        if live is not None:
            live.restore()
    calls=holdout.observed.observations(folder,rows,expected,run,hold['observed_calls']['processes'])
    require(calls['n']==len(rows) and np.array_equal(real,banks['reference']), 'Final reference or ordinary image count differs')
    stats=estimates({'stock':stock,'selected':banks['selected']},real,study.groups(rows),dict(selected='selected',baseline='stock'))
    head.verify_numbers(stats['scores']['stock'],donor['score'])
    require(abs(stats['scores']['selected']['fid']-ordinary['scores']['selected']['fid'])<1e-5, 'Independent image FID differs')
    report=dict(n=len(rows),run=run,decision=digest(OUT/'decision.json'),gains=route['gains'],ordinary=ordinary,
                observations=calls,donor=donor,statistics=stats)
    head.store_result(OUT/'quality.json',report)


def timing(rows,spec,route,hold,*,replay):
    measured=read(OUT/'quality.json')
    require(measured['decision']==digest(OUT/'decision.json') and measured['run']==digest(OUT/'execution.json')
            and measured['n']==5000,'Missing verified candidate quality run')
    bind=dict(quality=digest(OUT/'quality.json'),decision=digest(OUT/'decision.json'),protocol=digest(OUT/'protocol.json'),
              arms=list(ARMS),order=study.objhash(reference.timing_order(rows,list(ARMS))))
    freeze(OUT/'timing_execution.json',bind)
    clock=OUT/'latency.json'
    session=OUT/'timing_session.json'
    if not clock.is_file():
        require(not replay, 'Missing original paired timing')
        require(holdout.implementation(spec)==IMPL, 'Changed timing deployment or physical inputs')
        holdout.cap.midpoint.prepare_device()
        process=head.process_id()
        require(process not in measured['observations']['processes']+hold['observed_calls']['processes'],
                'Start a fresh process for the paired timing')
        record(session,dict(process=process,execution=digest(OUT/'timing_execution.json')))
        run=digest(session)
        live=holdout.deploy.Deployment(native_roles(route),spec)
        try:
            with live.timing():
                seconds=study.benchmark(OUT,live,rows,list(ARMS),run)
        finally:
            live.restore()
    else:
        previous=read(session)
        require(previous['execution']==digest(OUT/'timing_execution.json') and len(previous['process'])==3 and
                previous['process'] not in measured['observations']['processes']+hold['observed_calls']['processes'],
                'Different timing session')
        run=digest(session)
        seconds=study.benchmark(OUT,None,rows,list(ARMS),run)
    reference.validate_timing(read(clock),list(ARMS),rows,run,reference.timing_order(rows,list(ARMS)))
    return seconds


def closed(route):
    require(not any((OUT/f).exists() for f in ('ordinary','execution.json','quality.json','timing_execution.json','timing_session.json',
            'latency.json','confirmation.json','deployment_sources.csv')), 'Closed gate has final generation or clock artifacts')
    freeze(OUT/'completion.json',dict(status='closed',n=0,new_final_images=0,reused_stock_images=0,
          warmups=0,new_timed_calls=0,reason=route['reason'],decision=digest(OUT/'decision.json')))


def finish(seconds):
    quality_hash=digest(OUT/'quality.json')
    clock_hash=digest(OUT/'latency.json')
    freeze(OUT/'confirmation.json',dict(quality=quality_hash,clock=clock_hash,decision=digest(OUT/'decision.json'),
           n=5000,median_seconds=seconds,timing_ratio=seconds['selected']/seconds['stock']))
    freeze(OUT/'completion.json',dict(status='measured',n=5000,new_final_images=5000,reused_stock_images=5000,
           warmups=6,new_timed_calls=20,decision=digest(OUT/'decision.json'),confirmation_sha256=digest(OUT/'confirmation.json'),
           quality_sha256=quality_hash,latency_sha256=clock_hash))


def deployment_table(report, seconds):
    donor=release_source()
    require(report['donor']['stock_completion_sha256']==digest(DONOR/'completion.json')
            and donor['generated_sha256']==report['donor']['feature_sha256']['stock']
            and donor['reference_sha256']==report['donor']['feature_sha256']['reference'], 'Different release table')
    clock=read(OUT/'latency.json')
    rows=[donor]
    for arm in ARMS:
        samples=[s['seconds'] for s in clock['samples'][arm]]
        require(len(samples)==10 and median(samples)==seconds[arm], 'Unmatched paired deployment timing')
        source=dict(donor,protocol='sana_mjhq_channel_gradient5000',method=arm,
                    fid=report['statistics']['scores'][arm]['fid'],seconds=seconds[arm],
                    min_seconds=min(samples),max_seconds=max(samples),calls=len(samples),
                    score_source=rel(OUT/'quality.json'),score_sha256=digest(OUT/'quality.json'),
                    fid_key=f'statistics/scores/{arm}/fid',timing_source=rel(OUT/'latency.json'),
                    timing_sha256=digest(OUT/'latency.json'),samples_key='samples/'+arm)
        if arm=='selected':
            folder=OUT/'ordinary/features'
            hashes=report['ordinary']['feature_sha256']
            source.update(generated=rel(folder/'selected.npz'),generated_sha256=hashes['selected'],
                          reference=rel(folder/'reference.npz'),reference_sha256=hashes['reference'])
        verify_point(source)
        rows.append(source)
    output=StringIO(newline='')
    writer=csv.DictWriter(output,fieldnames=list(donor),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue(),rows


def publish(route):
    body=['# SANA 末步通道更新的统一 MJHQ5000 终评','',
          f"120 条 MJHQ 训练样本上的原生图像 FID 选中了 `{route['selected']}`，FID120 为 {route['fit_fid']:.6f}。"]
    if route['holdout_delta'] is not None:
        body += ['',f"在独立的 400 条提示上，候选减发行版的原生 ΔFID400 为 {route['holdout_delta']:+.6f}，"
                    f"单图中位延迟比为 {route['holdout_ratio']:.6f}。"]
    if not route['promote']:
        reasons={'stock_selected':'训练阶段选中发行版原始调度器。','fid400':'候选未达到原生 FID400 严格降低的晋级条件。',
                 'latency400':'候选的原生单图延迟超过发行版的 1.05 倍。'}
        body+=['',reasons[route['reason']]+'本次终评新增生成图像 0 张，预热和计时调用均为 0 次。','',
               '[训练与独立留出结果](../mjhq_channel_gradient_v1/holdout_report.md) · [终评决策](decision.json)']
    else:
        report=read(OUT/'quality.json')
        terms=report['statistics']['contrasts']['selected_minus_baseline']
        scores=read(OUT/'confirmation.json')
        csv_text,rows=deployment_table(report,scores['median_seconds'])
        write_report(OUT/'deployment_sources.csv',csv_text)
        low,high=terms['approximate_t95']
        body+=['','所有配置使用同一组 5,000 条提示、种子和 MJHQ 参考 JPEG，分辨率 1024×1024，'
                  'CFG 4.5，20 步。发行版与通道更新共用原生 NVFP4 权重，候选重新生成 5,000 张图像。','',
               '| 部署与计时来源 | FID5000 | 单图中位秒数 | 十次计时范围（秒） |','| --- | ---: | ---: | ---: |']
        labels=('发行版，原测','发行版，与候选同场重测','FID120 选中的 32 通道更新，与发行版同场')
        for label,r in zip(labels,rows,strict=True):
            body.append(f"| {label} | {float(r['fid']):.5f} | {float(r['seconds']):.5f} | "
                        f"{float(r['min_seconds']):.5f}–{float(r['max_seconds']):.5f} |")
        body+=['',f"候选减发行版的配对 ΔFID5000 为 {terms['delta']:+.5f}，"
                   f"十个分层配对删组的近似 95% 区间为 [{low:+.5f}, {high:+.5f}]。"
                   f"同场候选与发行版的单图中位延迟比为 {scores['timing_ratio']:.5f}。",'',
               '发行版两行复用同一组归档的 5,000 张生成图。每次计时均从缓存文本嵌入开始，涵盖去噪、解码和 PIL 转换，'
               '每配置预热三次、同步测量十次。每个质量删组含十类各五十张图。','',
               '[部署数据来源](deployment_sources.csv) · [特征统计与删组](quality.json) · [同场计时](latency.json) · '
               '[选择与晋级](decision.json)','',
               '```bash','OPENBLAS_NUM_THREADS=3 .venv/bin/python scripts/fid_research/verify_deployment_table.py '
               '--index results/sana/mjhq_channel_gradient_final5000_v1/deployment_sources.csv','```']
    write_report(OUT/'README.md','\n'.join(body)+'\n')


def write_report(path, text):
    if path.exists():
        require(path.read_text()==text, 'Published evidence differs at '+str(path))
    else:
        atomic_write_text(path,text)


def run(stage):
    rows,spec,plan=prepare()
    if stage=='prepare':
        return
    if stage=='verify':
        require((OUT/'decision.json').is_file() and (OUT/'completion.json').is_file(), 'Missing completed allocation')
    route,hold=decision(spec)
    if not route['promote']:
        closed(route)
        publish(route)
    elif stage=='quality':
        quality(rows,spec,plan,route,hold,replay=(OUT/'quality.json').exists())
    elif stage=='time':
        finish(timing(rows,spec,route,hold,replay=False))
    if stage=='verify':
        require((OUT/'completion.json').is_file(),'Missing final completion')
        if route['promote']:
            quality(rows,spec,plan,route,hold,replay=True)
            finish(timing(rows,spec,route,hold,replay=True))
            publish(route)
        end=OUT/'completion.json'
        freeze(OUT/'publication.json',dict(completion=digest(end),report=digest(OUT/'README.md'),
               deployment_sources=digest(OUT/'deployment_sources.csv') if route['promote'] else None))
        atomic_write_text(OUT/'verified.sha256',digest(end)+'  '+rel(end)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','gate','quality','time','verify'))
    stage=parser.parse_args().stage
    with (OUT/'.lock').open('a+b') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(stage)
