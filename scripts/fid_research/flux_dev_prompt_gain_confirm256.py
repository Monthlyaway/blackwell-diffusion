"""Prospective ordinary FLUX-dev FID256 and paired native timing for a prompt-selected FF gain."""
import argparse
import csv
from io import StringIO
from importlib.metadata import distribution
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path

import numpy as np

from atomic_metadata import atomic_write_text
from audit_next_round_data import lexical
import flux_dev_prompt_deployment as deploy
import flux_dev_prompt_gain_fid as policy
import verify_flux_prompt_gain as independent
from paired_fid_sensitivity import paired_sensitivity
from pixart_poll_winner import store_result
from search_flux_gains import save
from verify_deployment_table import gaussian_fid, verify as verify_deployment

ROOT, pooled, old = policy.ROOT, policy.pooled, policy.OUT
OUT = old.parent/'prompt_gain_confirm256_v1'
MANIFEST = policy.SOURCE/'official/confirm/a1.000000000_f1.000000000/manifest.json'
COMMON_REFERENCE = ROOT/'results/flux/direct_fid_gains_v1/confirm/real.npz'
ARMS = ('unit','challenger','adaptive')
digest, require, read, rel = policy.digest, policy.require, policy.read, policy.rel
grid = pooled.images


def bind():
    study, train, extra = policy.register()
    confirm = Path(study['confirm']['path'])
    rows = read(confirm)
    require(len(rows)==256 and rows==read(MANIFEST) and policy.row_hash(rows)==study['confirm']['selected_rows_sha256'], 'Changed confirmation panel')
    for fn in (lambda r:r['id'], lambda r:lexical(r['prompt']), lambda r:digest(Path(r['reference_image']))):
        identifiers = set(map(fn, rows))
        require(len(identifiers)==256 and identifiers.isdisjoint(map(fn,train+extra)), 'Confirmation overlaps earlier prompts')
    timing = grid.timing_order(rows,list(ARMS))
    files = [Path(__file__), Path(deploy.__file__), Path(independent.__file__), Path(policy.__file__),
             Path(deploy.native_groups.__code__.co_filename), Path(grid.__file__), Path(grid.validate_timing.__code__.co_filename),
             Path(verify_deployment.__code__.co_filename), MANIFEST,
             old/'protocol.json', old/'selection.json', old/'train_verification.json',
             policy.SOURCE/'confirmation.json', policy.DONOR/'protocol.json', confirm]
    dist=distribution('nunchaku')
    wheel={str(p):digest(dist.locate_file(p)) for p in dist.files
           if str(p) in ('nunchaku/models/linear.py','nunchaku/models/transformers/transformer_flux_v2.py')
           or str(p).startswith('nunchaku/_C.') and str(p).endswith('.so')}
    require(len(wheel)==3,'Incomplete FLUX native extension and transformer binding')
    spec = dict(sources={rel(p):digest(p) for p in files},wheel=wheel, checkpoint=study['source']['official']['native_checkpoint_sha256'],
                scorer=study['feature_policy'], settings=dict(resolution=1024,steps=50,cfg=3.5,batch_size=1,max_length=512),
                points=policy.POINTS, panel=rel(confirm), n=256, ordered_rows_sha256=policy.row_hash(rows),
                reference_jpegs_sha256=policy.row_hash([digest(Path(r['reference_image'])) for r in rows]),
                timing_order_sha256=policy.row_hash(timing), fit=read(old/'selection.json')['winner'],
                gate='The FID-trained overall winner must be adaptive and strictly lower on primary matched FID128 than both static arms.',
                quality='Generate every adaptive image online. Reuse verified original unit and, if available, prior constant-high PNG banks. '
                        'Generate the missing high arm on the identical 256 prompts. Score all three against the original matched JPEG features.',
                disjoint='Confirm256 is disjoint from original128 and extra128 by ID, normalized text and JPEG bytes. '
                         'Original unit FID256 was already public. The pooled static policy evaluates this panel independently.',
                clock='Fresh common process, one resident checkpoint, same 13 confirm256 rows interleaved, 3 warmups and 10 timed calls per arm. '
                      'Include text-cache I/O, CPU online prediction, actual BF16 FF-bank copy, transfer, denoising and PIL. '
                      'Static endpoints installed before their timers; adaptive endpoint installed on every call inside its timer.',
                uncertainty='Eight paired random deletion groups of 32, PCG64 seed 20261208. Report adaptive minus both static arms, t(7) intervals.')
    path=OUT/'protocol.json'
    if path.is_file():
        require(spec==read(path)['plan'], 'Changed FID256 protocol')
    else:
        policy.before_generation()
        require(not (old/'outcome.json').exists(), 'Register before routing holdout is scored')
        save(path,dict(registered_utc=datetime.now(timezone.utc).isoformat(),plan=spec),immutable=True)
    return study,train,rows


def eligible(winner, scores):
    require(winner in ARMS and all(np.isfinite(scores[a]) for a in (*ARMS,'selected')), 'Invalid routing evaluation')
    require(scores['selected']==scores[winner], 'Held-out overall choice differs from training winner')
    return winner=='adaptive' and scores['adaptive'] < min(scores['unit'],scores['challenger'])


def gate():
    choice, large = independent.prior()
    proof = independent.holdout_check(choice,large)
    end=read(old/'outcome.json')
    require(end['n']==proof['rows']==128 and end['winner']==choice['winner'] and
            end['selection']==digest(old/'selection.json') and end['donor']==digest(policy.DONOR/'selection.json'),
            'Holdout is not tied to its frozen rule and measured native banks')
    hold_artifact=read(old/'holdout_sources.json')
    donor=read(policy.DONOR/'selection.json')
    registered_rows=read(policy.NEW)
    source_run=digest(policy.DONOR/'extra128/execution.json')
    _,report=grid.measure(policy.DONOR/'extra128',registered_rows,list(policy.ARMS),source_run,
                          read(policy.SOURCE/'design.json')['feature_policy'])
    require(donor['run']==source_run and donor['manifest']==digest(policy.NEW) and
            report['feature_sha256']==donor['new_bank']['feature_sha256'] and
            report['ordered_receipts_sha256']==donor['new_bank']['ordered_receipts_sha256'] and
            {k:v['sha256'] for k,v in hold_artifact['physical_feature_banks'].items()}==report['feature_sha256'],
            'Offline holdout does not reproduce both native endpoint PNG banks')
    scores=end['scores']['matched_real128']
    result=dict(promote=eligible(choice['winner'],scores),winner=choice['winner'],fid128=scores,
                protocol=digest(OUT/'protocol.json'),outcome=digest(old/'outcome.json'),verification=proof)
    store_result(OUT/'decision.json',result)
    return read(OUT/'decision.json')


def controls(study,train,rows):
    points, banks, paths, _, ref, refhash = pooled.prior_panel(study,rows,train)
    result = {'unit':banks[tuple(points['unit'])]}
    sources = {'unit':paths[tuple(points['unit'])],
               'reference':dict(path=rel(COMMON_REFERENCE),sha256=refhash)}
    require(digest(COMMON_REFERENCE)==refhash,'Different portable reference archive')
    higher = tuple(policy.POINTS['challenger'])
    if higher in banks:
        result['challenger'], sources['challenger'] = banks[higher], paths[higher]
    done = read(policy.DONOR/'completion.json')
    folder = policy.DONOR/'confirm'
    run = digest(folder/'execution.json')
    ex = read(folder/'execution.json')
    sel = read(policy.DONOR/'selection.json')
    require(done['status']=='measured' and done['n']==len(rows) and done['run']==run and
            done['selection']==ex['selection']==digest(policy.DONOR/'selection.json') and
            done['reference']==ex['reference']==refhash and ex['ordinary'] and
            ex['manifest']==study['confirm']['selected_rows_sha256'] and done['points']==ex['points'] and
            ex['points']['pooled']==sel['gains'] and ex['source_confirmation']==digest(policy.SOURCE/'confirmation.json'),
            'Changed pooled confirm256 donor')
    if tuple(sel['gains'])==higher and 'challenger' not in result:
        require(ex['new_quality_arms']==['pooled'] and done['new_images']==256, 'Missing independent challenger')
        fresh,report=grid.measure(folder,rows,['pooled'],run,study['feature_policy'])
        require(np.allclose(fresh['reference'],ref,rtol=1e-4,atol=1e-3) and
                done['sources']['pooled']==dict(path=rel(folder/'features/pooled.npz'),sha256=report['feature_sha256']['pooled'])
                and abs(gaussian_fid(fresh['pooled'],ref)-done['scores']['pooled'])<1e-7, 'Incompatible high-gain donor')
        result['challenger'],sources['challenger']=fresh['pooled'],done['sources']['pooled']
    return result,sources,ref


def session():
    # /proc stat field 22 is the process start in ticks; include boot ID to distinguish PID reuse.
    start=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]
    return f"{Path('/proc/sys/kernel/random/boot_id').read_text().strip()}-{os.getpid()}-{start}"


def quality(study,train,rows,*,verify):
    banks,sources,ref=controls(study,train,rows)
    new=(['challenger'] if 'challenger' not in banks else [])+['adaptive']
    choice=read(old/'selection.json')
    spec=dict(protocol=digest(OUT/'protocol.json'),decision=digest(OUT/'decision.json'),new_arms=new,
              donors=sources,pooled_completion=digest(policy.DONOR/'completion.json'))
    save(OUT/'execution.json',spec,immutable=True)
    run=digest(OUT/'execution.json')
    folder=OUT/'ordinary'
    live=None
    if not verify:
        live=deploy.Deployment(study,choice['model'],rows)
        def observe(row,x,high):
            store_result(OUT/'routes'/(row['filename']+'.json'),dict(run=run,id=row['id'],seed=row['seed'],
                         embedding_sha256=policy.tensor_hash(x),challenger=high))
        live.observer=observe
    fresh,report=grid.measure(folder,rows,new,run,study['feature_policy'],live)
    if live:
        save(OUT/'quality_sessions'/(session()+'.json'),dict(run=run,runtime=live.runtime()),immutable=True)
    require(np.allclose(ref,fresh.pop('reference'),rtol=1e-4,atol=1e-3), 'Real features differ across scorer processes')
    embeddings=policy.embedding_bank(rows,study['source']['official']['encoder_provenance'])
    routes=[]
    for row,x in zip(rows,embeddings,strict=True):
        path=OUT/'routes'/(row['filename']+'.json')
        high=bool(deploy.policy.predict(choice['model'],x[None])[0])
        require(read(path)==dict(run=run,id=row['id'],seed=row['seed'],embedding_sha256=policy.tensor_hash(x),challenger=high),
                'Online decision differs from frozen prompt policy')
        routes.append(high)
    banks.update(fresh)
    sources.update({arm:dict(path=rel(folder/'features'/(arm+'.npz')),sha256=report['feature_sha256'][arm]) for arm in new})
    scores={a:gaussian_fid(banks[a],ref) for a in ARMS}
    comparisons={a:paired_sensitivity(banks['adaptive'],banks[a],ref,8,20261208) for a in ('unit','challenger')}
    for arm in comparisons:
        require(abs(comparisons[arm]['full']['difference']-(scores['adaptive']-scores[arm]))<1e-7, 'Paired difference mismatch')
    sessions={p.stem:digest(p) for p in sorted((OUT/'quality_sessions').glob('*.json'))}
    require(sessions and all(read(OUT/'quality_sessions'/(s+'.json'))['run']==run for s in sessions), 'Missing quality session')
    result=dict(run=run,n=len(rows),scores=scores,contrasts=comparisons,new_images=len(rows)*len(new),
                fresh_arms=new,adaptive_raised=sum(routes),routes_sha256=policy.row_hash(routes),ordinary=report,
                sources=sources,sessions=sessions)
    store_result(OUT/'quality.json',result)


def clock(study,rows,*,verify):
    measured=read(OUT/'quality.json')
    require(measured['run']==digest(OUT/'execution.json') and measured['n']==256, 'Different measured panel')
    marker=OUT/'timing.json'
    quality_hash=digest(OUT/'quality.json')
    if not marker.exists():
        require(not verify,'Missing original paired timing')
        ident=session()
        require(ident not in measured['sessions'],'Start a fresh process for timing')
        folder=OUT/'timing_sessions'/ident
        folder.mkdir(parents=True,exist_ok=False)
        save(folder/'execution.json',dict(quality=quality_hash,session=ident),immutable=True)
        run=digest(folder/'execution.json')
        live=deploy.Deployment(study,read(old/'selection.json')['model'],rows[:13])
        values=grid.benchmark(folder,live,rows,list(ARMS),run)
        save(folder/'runtime.json',live.runtime(),immutable=True)
        save(marker,dict(quality=quality_hash,session=ident,run=run,median_seconds=values,
             latency_sha256=digest(folder/'latency.json'),runtime_sha256=digest(folder/'runtime.json')),immutable=True)
    receipt=read(marker)
    ident=receipt['session']
    folder=OUT/'timing_sessions'/ident
    require(ident not in measured['sessions'] and receipt['quality']==quality_hash and
            read(folder/'execution.json')==dict(quality=quality_hash,session=ident) and
            receipt['run']==digest(folder/'execution.json') and receipt['runtime_sha256']==digest(folder/'runtime.json') and
            receipt['latency_sha256']==digest(folder/'latency.json'), 'Incomplete paired clock')
    raw=read(folder/'latency.json')
    grid.validate_timing(raw,list(ARMS),rows,receipt['run'],grid.timing_order(rows,list(ARMS)))
    require(raw['median_seconds']==receipt['median_seconds'],'Incorrect clock medians')
    end=dict(status='measured',decision=digest(OUT/'decision.json'),quality=quality_hash,n=256,
             new_quality_images=measured['new_images'],warmups=9,timed_calls=30,timing=digest(marker))
    save(OUT/'completion.json',end,immutable=True)


def closed():
    require(not any((OUT/p).exists() for p in ('ordinary','execution.json','quality.json','routes','timing_sessions','timing.json')),
            'Closed decision has GPU artifacts')
    save(OUT/'completion.json',dict(status='closed',decision=digest(OUT/'decision.json'),n=0,new_quality_images=0,
                                     warmups=0,timed_calls=0),immutable=True)


def deployment_table(q,t):
    clock=OUT/'timing_sessions'/t['session']/'latency.json'
    raw=read(clock)
    ref=q['sources']['reference']
    table=StringIO()
    for i,arm in enumerate(ARMS):
        seconds=[s['seconds'] for s in raw['samples'][arm]]
        gen=q['sources'][arm]
        record=dict(model='flux_dev',protocol='flux_dev_prompt_gain_confirm256',method=arm,count=256,steps=50,
                    resolution=1024,fid=q['scores'][arm],seconds=t['median_seconds'][arm],
                    min_seconds=min(seconds),max_seconds=max(seconds),calls=len(seconds),
                    manifest=rel(MANIFEST),manifest_sha256=digest(MANIFEST),
                    generated=gen['path'],generated_sha256=gen['sha256'],reference=ref['path'],reference_sha256=ref['sha256'],
                    score_source=rel(OUT/'quality.json'),score_sha256=digest(OUT/'quality.json'),fid_key='scores/'+arm,
                    timing_source=rel(clock),timing_sha256=t['latency_sha256'],samples_key='samples/'+arm)
        verify_deployment(record)
        if i==0:
            writer=csv.DictWriter(table,fieldnames=list(record),lineterminator='\n')
            writer.writeheader()
        writer.writerow(record)
    atomic_write_text(OUT/'deployment_sources.csv',table.getvalue())


def publish(route):
    if not route['promote']:
        text='# FLUX.1-dev 提示词增益的 256 图确认\n\n独立 FID128 晋级规则关闭，本轮新增生成、预热和计时次数均为 0。'
    else:
        q=read(OUT/'quality.json')
        t=read(OUT/'timing.json')
        seconds=t['median_seconds']
        deployment_table(q,t)
        lines=['# FLUX.1-dev 提示词增益的 256 图确认','',
               '每种方法在相同 256 条提示和种子上提供一张 1024×1024、50 步、CFG 3.5 的普通原生 NVFP4 图像。'
               f"动态模型根据每次调用实际读取的文本向量在 {q['adaptive_raised']}/256 条上提高前馈增益。",'',
               '| 配置 | FID256 | 中位秒/图 |','| --- | ---: | ---: |']
        for arm in ARMS:
            lines.append(f"| {arm} | {q['scores'][arm]:.6f} | {seconds[arm]:.5f} |")
        for a,c in q['contrasts'].items():
            lo,hi=c['approximate_t95']
            lines+=['',f"动态减 {a} 的 ΔFID256 为 {c['full']['difference']:+.6f}，"
                       f"八个配对删组的近似 95% 区间为 [{lo:+.6f}, {hi:+.6f}]。"
                       f"二者同场中位延迟比为 {seconds['adaptive']/seconds[a]:.6f}。"]
        lines+=['','该面板先前已报告单位增益基线。时间使用同一进程、同一组提示交错测量，'
                '各配置三次预热、十次同步单图调用。动态配置的计时包括从缓存读取文本、预测、安装前馈因子和生成 PIL 图像。','',
                '[图像特征、删组与物理来源](quality.json) · [同场计时来源](timing.json) · [可复算三臂部署表](deployment_sources.csv)']
        text='\n'.join(lines)
    atomic_write_text(OUT/'result.md',text+'\n')


def main(stage):
    study,train,rows=bind()
    if stage=='register':
        return
    if stage=='verify':
        require((OUT/'completion.json').is_file(), 'Missing completion')
    route=gate()
    if not route['promote']:
        closed()
        publish(route)
    elif stage=='quality' or stage=='verify':
        quality(study,train,rows,verify=stage=='verify' or (OUT/'quality.json').exists())
    if route['promote'] and stage in ('time','verify'):
        clock(study,rows,verify=stage=='verify')
    if stage=='verify':
        publish(route)
        path=OUT/'completion.json'
        save(OUT/'publication.json',dict(completion=digest(path),report=digest(OUT/'result.md'),
             deployment_sources=digest(OUT/'deployment_sources.csv') if route['promote'] else None),immutable=True)
        atomic_write_text(OUT/'verified.sha256',digest(path)+'  '+rel(path)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('register','gate','quality','time','verify'))
    stage=parser.parse_args().stage
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main(stage)
