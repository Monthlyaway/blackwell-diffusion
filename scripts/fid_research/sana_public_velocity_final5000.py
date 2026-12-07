"""Run the registered SANA velocity-head FID5000 allocation if its independent FID400 gate passes."""
import argparse
from collections import Counter
import fcntl
from pathlib import Path
from uuid import uuid4

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file
import torch

from atomic_metadata import atomic_write_text
from flux_final5000 import final_rows
from pixart_kv_final5000 import gaussian_scores
from pixart_scope_baselines400 import timing_order,validate_timing
import sana_exact_bias_final5000 as archived
import sana_public_velocity_fid as head

stock,study= head.stock,head.study
ROOT,OUT=head.ROOT,head.OUT.parent/'public_velocity_final5000_v1'
read,require,digest,freeze,objhash=head.read,head.require,head.digest,head.freeze,head.objhash
PARENT='a31b91a6044605e92a465a269fad52d8fe562f2018a6c99ad5730d2d3fddd8c5'
ELIGIBLE='winner != stock and heldout winner-minus-stock FID < 0 and median winner/stock latency <= 1.05'


def prepare():
    # Only protocols, development weights, final manifests and reference inputs are accessed here.
    spec=read(head.OUT/'protocol.json')
    donor_root=archived.public.OUT
    prior=read(donor_root/'protocol.json')
    allocation=read(donor_root/'decision.json')
    dspec=read(archived.public.fit.OUT/'protocol.json')
    common=read(archived.public.COMMON/'reference_inputs.json')
    rows=final_rows()
    labels=study.groups(rows)
    panel=spec['panel_audit']['panels']['final5000']
    weights=head.head_sources()
    require(digest(head.OUT/'protocol.json')==PARENT and spec['final_allocation']['eligible']==ELIGIBLE and
            spec['final_allocation']['panel']==panel['manifest'] and spec['schedule']==head.SCHEDULE and spec['arms']==list(head.ARMS)
            and spec['weights']=={a:head.word_ids(v) for a,v in weights.items()} and
            spec['source_sha256']=={p:digest(ROOT/p) for p in spec['source_sha256']},'Different registered head search, selection or deployment')
    require(prior['manifest_sha256']==panel['manifest_sha256']==common['manifest']==digest(ROOT/panel['manifest']) and
            prior['ordered_rows_sha256']==panel['ordered_rows_sha256']==objhash(rows) and
            prior['reference_sha256']==panel['references_sha256']==common['ordered_jpeg_sha256'] and
            prior['common_protocol_sha256']==digest(archived.public.COMMON/'protocol.json') and
            prior['group_assignments_sha256']==objhash(labels.tolist()) and
            all(sorted(Counter(r['category'] for r,g in zip(rows,labels,strict=True) if g==i).values())==[50]*10 for i in range(10)) and
            prior['n']==panel['n']==common['n']==len(rows)==5000,'Different final panel, groups or reference JPEGs')
    require(prior['fit_protocol_sha256']==digest(archived.public.fit.OUT/'protocol.json') and
            prior['source_sha256']=={p:digest(Path(__file__).with_name(p)) for p in prior['source_sha256']} and
            allocation['protocol_sha256']==digest(donor_root/'protocol.json') and allocation['arms']==['stock'] and
            allocation['physical']=={'stock':spec['release']} and dspec['physical']['stock']==stock.release_identity()==spec['release'] and
            spec['public_protocol_sha256']==dspec['stock_protocol_sha256']==digest(stock.OUT/'protocol.json') and
            dspec['scorer']==prior['scorer']==spec['scorer']==study.policy() and spec['settings']==dspec['settings']==dict(resolution=1024,steps=20,guidance=4.5,batch_size=1)
            and spec['tf32']==dspec['gen_tf32']==dict(cudnn=True,matmul=False) and spec['wheel']==head.fit.cap.repeat.wheel() and
            spec['native_logical_projections_per_denoiser']==160 and prior['gpu']=='NVIDIA GeForce RTX 5090',
            'Unmatched original-wheel donor, physical stock, scorer, runtime or settings')
    # The donor generates only the untouched release. The stock arm of the head study adds passive observers.
    with safe_open(stock.release.MODELDIR/'unquantized_layers.safetensors',framework='pt',device='cpu') as f:
        live_words=head.word_ids({k:f.get_tensor('proj_out.'+k).bfloat16() for k in ('weight','bias')})
    require(live_words==spec['weights']['stock'] and all(spec['physical'][a]==objhash(dict(release=spec['release'],
            heads=[spec['weights'][k] for k in head.SCHEDULE[a]])) for a in head.ARMS),'Stock release or head schedule hash differs')
    files=[Path(__file__),Path(head.__file__),Path(archived.__file__),Path(archived.public.__file__),Path(head.panels.__file__),
           Path(gaussian_scores.__code__.co_filename),Path(timing_order.__code__.co_filename),Path(head.confidence.__code__.co_filename),
           Path(study.measure.__code__.co_filename),Path(study.groups.__code__.co_filename),Path(study.generate_one.__code__.co_filename),
           Path(head.fit.save_exact.__code__.co_filename),Path(head.store_result.__code__.co_filename)]
    plan=dict(parent_protocol_sha256=PARENT,eligibility=ELIGIBLE,panel=panel,reference_sha256=prior['reference_sha256'],
              group_assignments_sha256=prior['group_assignments_sha256'],common_protocol_sha256=prior['common_protocol_sha256'],
              stock_protocol_sha256=digest(donor_root/'protocol.json'),stock_decision_sha256=digest(donor_root/'decision.json'),
              physical={'released':spec['release']},head_schedules=spec['schedule'],head_words=spec['weights'],schedule_physical=spec['physical'],
              release_repo=stock.release.REPO,release_revision=stock.release.REV,release_weights_sha256=digest(stock.OUT/'weights.json'),
              settings=spec['settings'],gen_tf32=spec['tf32'],wheel=spec['wheel'],scorer=spec['scorer'],gpu=prior['gpu'],
              development='Two distinct original-wheel processes on the same 400 search IDs, 3 arms, 2400 images. Lowest arithmetic mean of the two FIDs wins. Independent disjoint 400 confirms only winner and stock.',
              final='If and only if promoted, generate exactly 5000 new ordinary winner images. Reuse exact stock from its verified separate 5000 generation session on identical rows, seeds, embeddings, release and scorer. Do not pool development images or scores.',
              failure='Stop at the decision receipt with zero final images and zero final timing calls.',
              timing='Fresh two-arm interleaved 3 warmups + 10 medians per arm using the first 13 final rows and the original passive-observer deployment for both. Exclude load, arm selection and PNG output.',
              uncertainty='One winner minus stock contrast. Ten paired groups of 500, each with fifty rows per category. Full FID and leave-group-out t(9) sensitivity interval.',
              source_sha256={str(p.resolve().relative_to(ROOT)):digest(p) for p in files})
    require((OUT/'protocol.json').is_file() or not any((OUT/n).exists() for n in ('decision.json','ordinary','execution.json','confirmation.json')),
            'Missing prospective final protocol')
    freeze(OUT/'protocol.json',plan)
    return rows,spec,plan


def checked_gate(spec,sel,conf,done):
    selected,means=head.select({p:sel['fids'][p] for p in head.PASSES})
    require(sel['fids']['mean']==means and sel['selected']==conf['selected']==done['selected']==selected and
            sel['schedule']==spec['schedule'][selected] and sel['physical']==done['physical']==spec['physical'][selected] and
            done['status']=='measured' and done['search_images']==2400 and done['new_confirmation_images']==400*(1+(selected!='stock'))
            and sel['distinct_prompts']==conf['n']==400,'Parent search averages, schedule, counts or decision disagree')
    scores=conf['ordinary']['scores']
    times=conf['timing']['median_seconds']
    expected={'stock',selected}
    require(set(scores)==set(times)==expected and all(np.isfinite(times[a]) and times[a]>0 and np.isfinite(scores[a]['fid']) for a in expected),
            'Incomplete independently measured development arms')
    pair=conf['selected_minus_stock']['full']
    delta=pair['delta']['fid']
    ratio=times[selected]/times['stock']
    require(abs(pair['candidate']['fid']-scores[selected]['fid'])<1e-7 and abs(pair['original']['fid']-scores['stock']['fid'])<1e-7
            and abs((scores[selected]['fid']-scores['stock']['fid'])-delta)<1e-7 and ratio==conf['speed_ratio'],
            'Independent confirmation FIDs or ratio disagree')
    promote=(selected!='stock' and delta<0 and ratio<=1.05)
    require(promote==conf['promote']==done['promote'],'Different parent final allocation')
    return dict(promote=promote,selected=selected,search_fid=sel['fids'],independent_fid={a:scores[a]['fid'] for a in scores},
                delta400=delta,median_latency_ratio400=ratio,schedule=sel['schedule'],physical=sel['physical'])


def gate(spec):
    hd=archived.verified(head.OUT,'verified.sha256')
    # This checks image bytes, native head schedule receipts, independent search processes, scorer and clocks.
    head.execute('verify')
    done,confirm,sel=[read(head.OUT/n) for n in ('completion.json','confirmation.json','selection.json')]
    require(hd==digest(head.OUT/'completion.json') and done['confirmation']==digest(head.OUT/'confirmation.json') and
            done['selection']==confirm['selection']==digest(head.OUT/'selection.json') and done['protocol']==sel['protocol']==PARENT
            and sel['sessions']==[digest(head.OUT/p/'completion.json') for p in head.PASSES] and
            confirm['timing']['latency_sha256']==digest(head.OUT/'confirm/latency.json') and
            sel['selected_head_sha256']==digest(head.OUT/'selected_head.safetensors'),'Changed sealed parent decision')
    g=checked_gate(spec,sel,confirm,done)
    release=dict(verified_completion=hd,selection_sha256=done['selection'],confirmation_sha256=done['confirmation'],
                 parent_sessions_sha256=sel['sessions'],confirm_session_sha256=digest(head.OUT/'confirm/completion.json'),
                 selected_weights_sha256=sel['selected_head_sha256'])
    data=dict(**g,parent=release,protocol_sha256=digest(OUT/'protocol.json'),new_final_images=5000 if g['promote'] else 0)
    freeze(OUT/'decision.json',data)
    return data


def export_head(spec,choice,*,replay):
    heads=head.head_sources()
    selected=load_file(head.OUT/'selected_head.safetensors')
    require(choice['promote'] and choice['selected'] in ('static','late') and
            head.word_ids(selected)==spec['weights']['diagonal']==head.word_ids(heads['diagonal']) and
            choice['parent']['selected_weights_sha256']==digest(head.OUT/'selected_head.safetensors'),'Invalid promoted head')
    folder=OUT/'deployment'
    path=folder/'heads.safetensors'
    require(not replay or path.is_file() and (folder/'deployment.json').is_file(),'Missing deployable artifact')
    words={role+'.'+k:v for role,weights in [('stock',heads['stock']),('diagonal',selected)] for k,v in weights.items()}
    sha=head.fit.save_exact(path,words)
    freeze(folder/'deployment.json',dict(selected=choice['selected'],schedule=choice['schedule'],physical=choice['physical'],
           base_release=spec['release'],release_repo=stock.release.REPO,release_revision=stock.release.REV,
           head_words=spec['weights'],weights_sha256=sha,decision_sha256=digest(OUT/'decision.json')))
    return folder


def load_export(folder,*,pipe=None):
    meta=read(folder/'deployment.json')
    path=folder/'heads.safetensors'
    require(meta['selected'] in ('static','late') and meta['schedule']==head.SCHEDULE[meta['selected']] and
            meta['release_repo']==stock.release.REPO and meta['release_revision']==stock.release.REV and
            meta['base_release']==stock.release_identity() and digest(path)==meta['weights_sha256'],'Wrong physical release or head export')
    packed=load_file(path,device='cpu')
    require(set(packed)=={role+'.'+k for role in ('stock','diagonal') for k in ('weight','bias')},'Incomplete head export')
    heads={r:{k:packed[r+'.'+k] for k in ('weight','bias')} for r in ('stock','diagonal')}
    words={r:head.word_ids(v) for r,v in heads.items()}
    require(words==meta['head_words'] and meta['physical']==objhash(dict(release=meta['base_release'],heads=[words[r] for r in meta['schedule']])),
            'Wrong exported schedule or resident weight identity')
    deployment=head.Deployment(heads,pipe=pipe)
    deployment.activate(meta['selected'])
    return deployment


def statistics(banks,real,labels,arm):
    require(arm in ('static','late') and set(banks)=={'stock',arm} and set(labels)==set(range(10)) and
            len(labels)==len(real) and len(set(np.bincount(labels)))==1 and all(x.shape==real.shape for x in banks.values()),
            'Expected one paired finalist and balanced omissions')
    score=gaussian_scores(banks,real,slice(None))
    omitted=[gaussian_scores(banks,real,labels!=j) for j in range(10)]
    delta=score[arm]['fid']-score['stock']['fid']
    drops=[q[arm]['fid']-q['stock']['fid'] for q in omitted]
    return dict(scores=score,deleted=omitted,selected_minus_stock=head.confidence(delta,drops))


def timing(deploy,rows,arm,run,plan,*,replay):
    roles=['stock',arm]
    order=timing_order(rows,roles)
    bound=OUT/'timing.json'
    # Separate attempt directory makes an interruption between raw timing and provenance safely retryable.
    if not bound.exists():
        require(not replay and deploy is not None,'Missing dedicated two-arm final timing')
        folder=OUT/'timing'/uuid4().hex
        process=head.process_id()
        deploy.verify_resident()
        seconds=study.benchmark(folder,deploy,rows,roles,run)
        deploy.verify_resident()
        freeze(bound,dict(run=run,physical={a:plan['schedule_physical'][a] for a in roles},process=process,
             clock=str((folder/'latency.json').relative_to(OUT)),sha256=digest(folder/'latency.json'),median_seconds=seconds,
             observed=plan['head_schedules'][arm],stock_observed=plan['head_schedules']['stock'],instrument='parent Deployment.image validates the entire 20-head trace for every timed and warm-up image'))
    meta=read(bound)
    clock=OUT/meta['clock']
    require(clock.resolve().is_relative_to((OUT/'timing').resolve()) and clock.name=='latency.json' and
            meta['run']==run and meta['sha256']==digest(clock) and meta['physical']=={a:plan['schedule_physical'][a] for a in roles}
            and meta['observed']==head.SCHEDULE[arm] and meta['stock_observed']==head.SCHEDULE['stock'],
            'Final timing was not bound to the two physical head schedules')
    raw=read(clock)
    validate_timing(raw,roles,rows,run,order)
    require(raw['median_seconds']==meta['median_seconds'],'Medians do not reproduce')
    return meta


def measure(stage,rows,spec,plan,choice):
    path,end=OUT/'confirmation.json',OUT/'completion.json'
    replay=stage=='verify' or path.is_file()
    require(stage!='verify' or path.is_file() and end.is_file(),'Missing measured final comparison')
    # First access to a final generation artifact occurs only after the prospective gate is frozen.
    reference_arm,real,donor=archived.released(rows,plan)
    embedding=head.panels.embeddings(rows,encode=False)
    require(embedding==donor['embeddings_sha256'],'Reused stock and candidate embeddings differ')
    arm=choice['selected']
    folder=export_head(spec,choice,replay=replay)
    binding=dict(gpu=plan['gpu'],references_sha256=plan['reference_sha256'],embeddings_sha256=embedding)
    ex=OUT/'execution.json'
    require(not replay or ex.is_file(),'Missing final run binding')
    freeze(ex,dict(decision_sha256=digest(OUT/'decision.json'),protocol_sha256=digest(OUT/'protocol.json'),
         donor_completion_sha256=donor['stock_completion_sha256'],donor_execution_sha256=donor['run'],deployment_sha256=digest(folder/'deployment.json'),
         candidate=arm,candidate_physical=choice['physical'],stock_physical=plan['physical']['released'],**binding))
    run=digest(ex)
    live=None
    ordinary=OUT/'ordinary'
    if not replay:
        stock.joint.shared.device_binding('velocity head final',rows,binding)
        live=load_export(folder)
    try:
        tracer=None if replay else head.Traced(live,ordinary,run)
        new,rep=study.measure(ordinary,rows,[arm],run,plan['scorer'],tracer)
        calls=head.call_audit(ordinary,rows,[arm],run,spec)
        require(np.array_equal(new['reference'],real),'Stock and candidate reference features differ')
        clocks=timing(live,rows,arm,run,plan,replay=replay)
    finally:
        if live is not None:
            live.restore()
    labels=study.groups(rows)
    require(objhash(labels.tolist())==plan['group_assignments_sha256'],'Different final paired clusters')
    stats=statistics({'stock':reference_arm,arm:new[arm]},real,labels,arm)
    head.verify_numbers(stats['scores']['stock'],donor['score'])
    require(abs(rep['scores'][arm]['fid']-stats['scores'][arm]['fid'])<1e-5,'Final candidate FID formulations disagree')
    result=dict(n=5000,new_quality_images=5000,reused_stock_images=5000,stage='final5000',run=run,selected=arm,
        physical=choice['physical'],schedule=choice['schedule'],ordinary=rep,calls=calls,statistics=stats,
        stock_generation='Separate verified original-wheel release session, stock head without the passive observer.',
        stock_donor=donor,paired_timing=clocks,timing_sha256=digest(OUT/'timing.json'),median_seconds=clocks['median_seconds'],
        selection_sha256=choice['parent']['selection_sha256'],decision_sha256=digest(OUT/'decision.json'),
        groups_sha256=plan['group_assignments_sha256'],deployment_sha256=digest(folder/'deployment.json'))
    head.store_result(path,result)
    proof=dict(status='measured',n=5000,selected=arm,run=run,confirmation_sha256=digest(path),
               deployment_sha256=result['deployment_sha256'],latency_sha256=clocks['sha256'],stock_completion_sha256=donor['stock_completion_sha256'])
    if stage=='verify':
        require(read(end)==proof,'Final completion differs from replay')
        atomic_write_text(OUT/'verified.sha256',f'{digest(end)}  {end.relative_to(ROOT)}\n')
    else:
        freeze(end,proof)


def execute(stage):
    rows,spec,plan=prepare()
    if stage=='prepare':
        return
    choice=gate(spec)
    if stage=='gate' or not choice['promote']:
        return
    measure(stage,rows,spec,plan,choice)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('prepare','gate','run','verify'))
    stage=p.parse_args().stage
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(stage)
