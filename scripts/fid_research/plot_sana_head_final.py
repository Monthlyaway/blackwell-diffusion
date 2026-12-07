"""Read the gated original-wheel SANA output-head comparison on the common MJHQ final5000."""
from collections import Counter

import numpy as np
from safetensors.torch import load_file
import torch

from compare_flux_supervisors import read_feature
from plot_common_native_final import matrix_sha
from plot_sana_public import verified
from pixart_scope_baselines400 import timing_order, validate_timing
import sana_public_velocity_final5000 as source

PANEL = 'sana_velocity_head5000'
TITLE = 'SANA · FID-selected output head on the common final 5,000'
PROTOCOL_SHA = '4afdc272a11c18daa1e1647e6ab89d09a00ad2d6895dcc85f23e145c8a28b916'
LABELS = {'stock':'Released head','static':'Paired LS, all steps','late':'Paired LS, steps 9–20'}
require, objhash = source.require, source.objhash


def gate(plot,root,parent):
    """Authenticate the decision only from the sealed development cohort and its registered allocation."""
    plan_path=root/'protocol.json'
    spec_path=parent/'protocol.json'
    require(plot.digest(plan_path)==PROTOCOL_SHA and plot.digest(spec_path)==source.PARENT,
            'Changed registered SANA head allocation')
    plan,spec=plot.read(plan_path),plot.read(spec_path)
    require(plan['parent_protocol_sha256']==source.PARENT and plan['eligibility']==source.ELIGIBLE
            and plan['head_schedules']==spec['schedule']==source.head.SCHEDULE and plan['head_words']==spec['weights']
            and plan['schedule_physical']==spec['physical'] and plan['physical']=={'released':spec['release']},
            'Different parent head selection or deployment family')
    sel,conf,end=[plot.read(parent/f) for f in ('selection.json','confirmation.json','completion.json')]
    development=source.checked_gate(spec,sel,conf,end)
    parent_sha=plot.digest(parent/'completion.json')
    sessions=[plot.digest(parent/stage/'completion.json') for stage in source.head.PASSES]
    held=parent/'confirm'
    require(end['selection']==conf['selection']==plot.digest(parent/'selection.json') and
            end['confirmation']==plot.digest(parent/'confirmation.json') and end['protocol']==sel['protocol']==source.PARENT
            and sel['sessions']==sessions and len(set(sessions))==2
            and conf['timing']['latency_sha256']==plot.digest(held/'latency.json')
            and sel['selected_head_sha256']==plot.digest(parent/'selected_head.safetensors'),'Changed sealed FID400 decision')
    proof=dict(verified_completion=parent_sha,selection_sha256=end['selection'],confirmation_sha256=end['confirmation'],
               parent_sessions_sha256=sessions,confirm_session_sha256=plot.digest(held/'completion.json'),
               selected_weights_sha256=sel['selected_head_sha256'])
    choice=plot.read(root/'decision.json')
    require(choice==dict(**development,parent=proof,protocol_sha256=PROTOCOL_SHA,
                         new_final_images=5000 if development['promote'] else 0),'Final allocation disagrees with verified development gate')
    return plan,choice


def checked_export(plot,root,parent,plan,choice):
    folder=root/'deployment'
    path=folder/'heads.safetensors'
    meta=plot.read(folder/'deployment.json')
    require(meta==dict(selected=choice['selected'],schedule=choice['schedule'],physical=choice['physical'],
                       base_release=plan['physical']['released'],release_repo=plan['release_repo'],
                       release_revision=plan['release_revision'],head_words=plan['head_words'],
                       weights_sha256=plot.digest(path),decision_sha256=plot.digest(root/'decision.json')),
            'Different exported checkpoint deployment')
    words=load_file(path,device='cpu')
    require(set(words)=={r+'.'+k for r in ('stock','diagonal') for k in ('weight','bias')}
            and all(t.dtype==torch.bfloat16 and tuple(t.shape)==((32,2240) if key.endswith('weight') else (32,))
                    for key,t in words.items()),'Invalid physical BF16 head export')
    expected=source.head.word_ids(load_file(parent/'selected_head.safetensors',device='cpu'))
    for role in ('stock','diagonal'):
        unpacked=source.head.word_ids({key:words[role+'.'+key] for key in ('weight','bias')})
        require(unpacked==plan['head_words'][role] and (role=='stock' or expected==unpacked),
                'Exported head words differ from frozen development weights')
    require(choice['physical']==objhash(dict(release=meta['base_release'],heads=[meta['head_words'][r] for r in meta['schedule']])),
            'Wrong physical schedule identity')
    return plot.digest(folder/'deployment.json')


def common_cohort(plot,plan,common):
    proto=plot.read(common/'protocol.json')
    ref=plot.read(common/'reference_inputs.json')
    info=plan['panel']
    manifest=plot.ROOT/info['manifest']
    cohort=plot.read(manifest)
    ids=[r['id'] for r in cohort]
    labels=source.study.groups(cohort)
    require(plot.digest(common/'protocol.json')==plan['common_protocol_sha256']
            and proto['files']['final_manifest']==dict(path=info['manifest'],sha256=info['manifest_sha256'])
            and plot.digest(manifest)==info['manifest_sha256']==ref['manifest'] and objhash(cohort)==info['ordered_rows_sha256']
            and objhash(ids)==ref['ordered_ids_sha256'] and plan['reference_sha256']==info['references_sha256']==ref['ordered_jpeg_sha256']
            and len(cohort)==len(set(ids))==info['n']==info['reference_jpeg_count']==ref['n']==5000
            and objhash(labels.tolist())==plan['group_assignments_sha256']
            and all(sorted(Counter(r['category'] for r,g in zip(cohort,labels,strict=True) if g==i).values())==[50]*10 for i in range(10)),
            'Different common MJHQ5000 manifest, reference or allocation groups')
    return cohort,labels


def read_bank(plot,folder,rows,hashes,key,policy,run,receipts):
    path=folder/'ordinary/features'/(key+'.npz')
    data,meta=read_feature(path,rows,hashes[key],dict(policy,run=run,source=key,ordered_receipts_sha256=receipts))
    require(data.dtype==np.float32 and len(meta['image_hashes'])==len(rows),'Wrong final feature precision or receipts')
    return data,meta,path


def stock_source(plot,folder,cohort,plan):
    end,ex,score=[plot.read(folder/f) for f in ('completion.json','execution.json','confirmation.json')]
    run=plot.digest(folder/'execution.json')
    decision=plot.read(folder/'decision.json')
    clock=folder/'latency.json'
    require(plot.digest(folder/'protocol.json')==ex['protocol_sha256']==plan['stock_protocol_sha256']
            and plot.digest(folder/'decision.json')==ex['decision_sha256']==score['decision_sha256']==plan['stock_decision_sha256']
            and ex['arms']==score['arms']==decision['arms']==['stock']
            and ex['physical']==score['physical']==decision['physical']=={'stock':plan['physical']['released']}
            and ex['gpu']==plan['gpu']=='NVIDIA GeForce RTX 5090' and ex['references_sha256']==plan['reference_sha256']
            and score['run']==end['run']==run and len(cohort)==score['n']==end['n']==5000 and end['status']=='measured'
            and end['unique_arms']==1 and end['confirmation_sha256']==plot.digest(folder/'confirmation.json')
            and end['latency_sha256']==score['latency_sha256']==plot.digest(clock)
            and score['order_sha256']==objhash(source.head.orders(cohort,['stock'],'masked-kv/ordinary'))
            and set(score['feature_sha256'])=={'stock','reference'},'Wrong released stock donor, physical model, FID or generation session')
    raw=plot.read(clock)
    validate_timing(raw,['stock'],cohort,run,timing_order(cohort,['stock']))
    require(score['median_seconds']==raw['median_seconds'],'Different archived donor clock')
    donor=dict(stock_completion_sha256=plot.digest(folder/'completion.json'),run=run,embeddings_sha256=ex['embeddings_sha256'],
               feature_sha256=score['feature_sha256'],score=score['statistics']['scores']['stock'],seconds=raw['median_seconds']['stock'],
               clock=plot.rel(clock),latency_sha256=end['latency_sha256'])
    return donor,score['rows_sha256']


def check_trace(plot,root,report,cohort,plan,arm,run):
    folder=root/'ordinary'
    sessions=sorted((folder/'sessions').glob('*/session.json'))
    traces={}
    processes=set()
    seen=set()
    ids={r['filename']:(r['id'],r['seed']) for r in cohort}
    for session in sessions:
        meta=plot.read(session)
        require(meta['resident']==plan['head_words'] and meta['run']==run,'Different original-wheel trace session')
        processes.add(tuple(meta['process']))
        traces[str(session.relative_to(folder))]=plot.digest(session)
        for path in session.parent.glob('*/*.json'):
            record=plot.read(path)
            require(path.parent.name==arm and path.stem in ids and ids[path.stem]==(record['id'],record['seed'])
                    and record['run']==run and record['arm']==arm and record['heads']==plan['head_schedules'][arm],
                    'Wrong traced head sequence or final prompt')
            seen.add(path.stem)
            traces[str(path.relative_to(folder))]=plot.digest(path)
    require(seen==set(ids) and sessions and report['sessions']==len(sessions)
            and report['processes']==sorted(map(list,processes)) and objhash(traces)==report['root_sha256'],
            'Changed verified final native session receipts')


def measured(plot,metrics,root,parent,donor_root,plan,choice):
    cohort,labels=common_cohort(plot,plan,source.archived.public.COMMON)
    arm=choice['selected']
    roles=['stock',arm]
    run=plot.digest(root/'execution.json')
    selection=root/'decision.json'
    score=root/'confirmation.json'
    donor,stock_receipts=stock_source(plot,donor_root,cohort,plan)
    deployment_sha=checked_export(plot,root,parent,plan,choice)
    ex,end,report=[plot.read(root/f) for f in ('execution.json','completion.json','confirmation.json')]
    require(ex==dict(decision_sha256=plot.digest(selection),protocol_sha256=PROTOCOL_SHA,
                     donor_completion_sha256=donor['stock_completion_sha256'],donor_execution_sha256=donor['run'],
                     deployment_sha256=deployment_sha,candidate=arm,candidate_physical=choice['physical'],
                     stock_physical=plan['physical']['released'],gpu=plan['gpu'],references_sha256=plan['reference_sha256'],
                     embeddings_sha256=donor['embeddings_sha256']) and run!=donor['run'],
            'Different finalist, donor generation session or embedding binding')
    require(report['stage']=='final5000' and report['n']==report['new_quality_images']==report['reused_stock_images']==len(cohort)
            and report['selected']==arm and report['physical']==choice['physical'] and report['schedule']==choice['schedule']
            and report['run']==run and report['stock_donor']==donor and report['selection_sha256']==choice['parent']['selection_sha256']
            and report['decision_sha256']==plot.digest(selection) and report['deployment_sha256']==deployment_sha
            and report['groups_sha256']==plan['group_assignments_sha256'], 'Wrong final allocation or donor feature identity')
    ordinary=report['ordinary']
    calls=report['calls']
    require(ordinary['run']==run and ordinary['n']==calls['unique_images']==len(cohort)
            and set(ordinary['feature_sha256'])=={arm,'reference'} and set(ordinary['scores'])=={arm}
            and ordinary['order_sha256']==objhash(source.head.orders(cohort,[arm],'masked-kv/ordinary'))
            and calls['processes'] and calls['sessions']>=1 and calls['observed_schedule']=={arm:choice['schedule']},
            'Wrong native head trace, finalist images or order')
    check_trace(plot,root,calls,cohort,plan,arm,run)
    timing_meta=source.timing(None,cohort,arm,run,plan,replay=True) if (root/'timing.json').is_file() else None
    require(timing_meta is not None and report['paired_timing']==timing_meta and report['timing_sha256']==plot.digest(root/'timing.json')
            and report['median_seconds']==timing_meta['median_seconds'] and timing_meta['sha256']!=donor['latency_sha256'],
            'Mixed archived stock clock with new two-arm interleaved timing')
    clock=root/timing_meta['clock']
    raw=plot.read(clock)
    require(end==dict(status='measured',n=5000,selected=arm,run=run,confirmation_sha256=plot.digest(score),
                      deployment_sha256=deployment_sha,latency_sha256=plot.digest(clock),stock_completion_sha256=donor['stock_completion_sha256']),
            'Wrong final completion')
    arrays,paths,hashes={}, {}, {}
    real=None
    for role,folder,bankhash,receipt,session in [
        ('stock',donor_root,donor['feature_sha256'],stock_receipts,donor['run']),
        (arm,root,ordinary['feature_sha256'],ordinary['ordered_receipts_sha256'],run)]:
        ref,meta,_=read_bank(plot,folder,cohort,bankhash,'reference',plan['scorer'],session,receipt)
        require(objhash(meta['image_hashes'])==plan['reference_sha256'] and (real is None or np.array_equal(real,ref)),
                'Different stock and finalist MJHQ reference features')
        real=ref
        arrays[role],_,paths[role]=read_bank(plot,folder,cohort,bankhash,role,plan['scorer'],session,receipt)
        hashes[role]=bankhash[role]
    ref_sha=matrix_sha(real)
    stat_key='/'.join(('sana-head-final-gaussian-v1',PROTOCOL_SHA,ref_sha,report['groups_sha256'],arm,hashes['stock'],hashes[arm]))
    if stat_key not in metrics.values:
        metrics.values[stat_key]=source.statistics(arrays,real,labels,arm)
    stats=metrics.values[stat_key]
    source.head.verify_numbers(stats,report['statistics'])
    source.head.verify_numbers(stats['scores']['stock'],donor['score'])
    require(abs(stats['scores'][arm]['fid']-ordinary['scores'][arm]['fid'])<1e-5,'Different ordinary finalist FID')
    evidence_abs,points={},[]
    ids=[r['id'] for r in cohort]
    for role in roles:
        value=stats['scores'][role]['fid']
        ci=source.head.confidence(value,[v[role]['fid'] for v in stats['deleted']])
        evidence_abs[role]=dict(fid=value,se=ci['se'],approximate_t95=ci['t95'],seconds=raw['median_seconds'][role])
        is_stock=role=='stock'
        donor_score=donor_root/'confirmation.json'
        params=dict(physical=plan['physical']['released'] if is_stock else choice['physical'],
                    schedule_physical=plan['schedule_physical'][role],head_schedule=plan['head_schedules'][role],
                    native_projections=160,total_projections=200,reference_array_sha256=ref_sha,
                    generation_run=donor['run'] if is_stock else run, timing_run=run,
                    generation_score_source=plot.rel(donor_score if is_stock else score),
                    generation_score_sha256=plot.digest(donor_score if is_stock else score),
                    donor_completion_sha256=donor['stock_completion_sha256'],donor_execution_sha256=donor['run'],
                    donor_feature_sha256=donor['feature_sha256']['stock'],deployment_sha256=deployment_sha)
        item=plot.Arm(paths[role],hashes[role],value,dict(median_seconds=raw['median_seconds'][role],samples=raw['samples'][role]),
                      params,[role],role,LABELS[role],'official' if is_stock else 'gain')
        row=plot.development_row('sana',PANEL,item,len(ids),ids,plan['panel']['manifest_sha256'],20,score,clock,selection)
        points.append(dict(row,fid_t95_lo=ci['t95'][0],fid_t95_hi=ci['t95'][1],fid_delete_se=ci['se'],
                           native_projection_count=160,total_projection_count=200))
    delta=stats['selected_minus_stock']
    pair=dict(model='sana',protocol=PANEL,contrast=arm+'_minus_stock',candidate=arm,baseline='stock',primary=True,
              difference=delta['value'],approximate_t95=delta['t95'],se=delta['se'],groups=10,group_hash=report['groups_sha256'],
              source=plot.rel(score),source_sha256=end['confirmation_sha256'])
    evidence=dict(panel=PANEL,status='measured',selected=arm,n=5000,absolute=evidence_abs,paired=pair,
                  reference_array_sha256=ref_sha,clock=plot.rel(clock),clock_sha256=end['latency_sha256'],donor_clock=donor['clock'],
                  decision=plot.rel(selection),score=plot.rel(score),score_sha256=end['confirmation_sha256'])
    return evidence,points,pair


def collect(plot,metrics,rows,paired,pending,rejected):
    root,parent,stock=source.OUT,source.head.OUT,source.archived.public.OUT
    decision=root/'decision.json'
    if not (parent/'verified.sha256').is_file() or not decision.is_file():
        missing=[plot.rel(p) for p in (parent/'verified.sha256',decision) if not p.is_file()]
        pending.append(dict(model='sana',study=root.name,missing=missing))
        return None
    verified(plot,parent)
    plan,choice=gate(plot,root,parent)
    if not choice['promote']:
        rejected.append(dict(model='sana',study=root.name,status='not_advanced',n=0,selected=choice['selected'],
                             source=plot.rel(decision),sha256=plot.digest(decision)))
        return None
    missing=[plot.rel(p/'verified.sha256') for p in (root,stock) if not (p/'verified.sha256').is_file()]
    if missing:
        pending.append(dict(model='sana',study=root.name,missing=missing))
        return None
    verified(plot,root)
    verified(plot,stock)
    evidence,points,pair=measured(plot,metrics,root,parent,stock,plan,choice)
    rows.extend(points)
    paired.append(pair)
    return evidence


def markdown(evidence):
    if evidence is None:
        return []
    pair=evidence['paired']
    lines=['### '+TITLE,'','| Physical head | FID5000 | 95% interval | Median s/image |','|---|---:|---:|---:|']
    for role,stats in evidence['absolute'].items():
        lo,hi=stats['approximate_t95']
        lines.append(f"| {LABELS[role]} | {stats['fid']:.4f} | [{lo:.4f}, {hi:.4f}] | {stats['seconds']:.4f} |")
    lo,hi=pair['approximate_t95']
    lines.extend(['',f"The selected head minus the release gave ΔFID {pair['difference']:+.4f} with a paired 95% interval [{lo:+.4f}, {hi:+.4f}]. The two generation sessions used identical MJHQ prompts, seeds, embeddings and reference features. A fresh interleaved session timed both heads. Intervals use ten balanced prompt-group deletions with t(9).",
                  f"[Frozen decision](../../{evidence['decision'].removeprefix('results/')}) · [Quality](../../{evidence['score'].removeprefix('results/')}) · [Matched timing](../../{evidence['clock'].removeprefix('results/')})",''])
    return lines
