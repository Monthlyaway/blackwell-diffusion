"""Read FID-selected dev V-row and smoothing-floor trials, retaining their own official timing sessions."""
from contextlib import ExitStack
import importlib
import json
import math
import os
from unittest.mock import patch

import numpy as np

import flux_dev_v_row_fid as v
import flux_dev_floor_fid as floor
import flux_dev_v_row_final5000 as final
from plot_common_native_final import matrix_sha

CASES = {
    'V row': ('flux_dev_v_row',v,final,'v_row_gain_final5000_v1'),
    'Text FF floor': ('flux_dev_floor',floor,None,'text_ff_floor_final5000_v1'),
}
TRIALS = {p+str(n):f'FLUX.1-dev · {label} FID selection · '+('independent 256' if n==256 else 'common final 5,000')
          for label,(p,*_) in CASES.items() for n in (256,5000)}
ROLES = ('unit','selected')
FAMILY = {'V row': ('rank32 V up','gain'), 'Text FF floor': ('block 1 text FF smooth','stable')}


def physical_panels(rows,n):
    result=[]
    for trial,(name,*_) in CASES.items():
        protocol=name+str(n)
        pair=[r for r in rows if (r['model'],r['protocol'])==('flux_dev',protocol)]
        if len(pair)<2:
            continue
        v.require(len(pair)==2 and {r['method'] for r in pair}==set(ROLES) and
                  all((r['count'],r['steps'],r['resolution'],r['calls'],r['trial_kind'])==(n,50,1024,10,trial)
                      and math.isfinite(r['fid']) and r['fid']>=0 and math.isfinite(r['seconds']) and r['seconds']>0 for r in pair)
                  and len({(r['timing_sha256'],r['score_sha256'],r['selection_sha256'],r['reference_array_sha256']) for r in pair})==1
                  and len({r['state_sha256'] for r in pair})==2,'Incomplete or mixed-session FLUX.1-dev study')
        result.extend(sorted(pair,key=lambda r:ROLES.index(r['method'])))
    if result:
        v.require(len({(r['ids_sha256'],r['quality_manifest_sha256'],r['checkpoint_sha256'],r['ordered_reference_images_sha256'],
                        r['encoder_sha256']) for r in result})==1,'Different prompts, reference JPEGs or released dev checkpoint across studies')
        units=[r for r in result if r['method']=='unit']
        v.require(len({r['timing_source'] for r in units})==len({r['timing_sha256'] for r in units})==len(units),
                  'Dev studies must retain separate official timing sessions')
        if n==5000:
            v.require(len({r['reference_array_sha256'] for r in result})==1,'Different common dev real reference matrices')
            v.require(len({(r['feature_sha256'],r['feature_array_sha256']) for r in result if r['method']=='unit'})==1,
                      'Different common official dev deployment across final studies')
    return result


def paired_for(rows,intervals):
    result=[]
    for protocol in dict.fromkeys(r['protocol'] for r in rows):
        pair={r['method']:r for r in rows if r['protocol']==protocol}
        ds=[d for d in intervals if (d['model'],d['protocol'])==('flux_dev',protocol)]
        v.require(set(pair)==set(ROLES) and len(ds)==1 and ds[0]['candidate']=='selected' and ds[0]['baseline']=='unit'
                  and ds[0]['source_sha256']==pair['unit']['score_sha256']==pair['selected']['score_sha256']
                  and math.isclose(ds[0]['difference'],pair['selected']['fid']-pair['unit']['fid'],abs_tol=1e-6,rel_tol=0.),
                  'Mismatched FID difference and official dev control')
        lo,hi=ds[0]['approximate_t95']
        v.require(math.isfinite(lo) and math.isfinite(hi) and lo<=ds[0]['difference']<=hi,'Invalid dev uncertainty interval')
        result.append(ds[0])
    return result


def verify_archive(mod,kind,n,spec,plot,metrics):
    with ExitStack() as ctx:
        if kind=='Text FF floor':
            # Reproduce the input environment checked by the frozen producer; restore it after replay.
            old=v.torch.get_num_threads()
            ctx.callback(v.torch.set_num_threads,old)
            env=spec['scorer']['blas_thread_environment']
            ctx.enter_context(patch.dict(os.environ,{k:str(x) for k,x in env.items() if x is not None}))
            for k,x in env.items():
                if x is None:
                    os.environ.pop(k,None)
        if n==5000:
            estimate=final.estimates
            def cached(unit,selected,real,labels):
                key='/'.join(('dev-physical-FID5000',plot.digest(mod.OUT/'implementation.json'),v.objhash(labels.tolist()),
                              matrix_sha(unit),matrix_sha(selected),matrix_sha(real)))
                if key not in metrics.values:
                    metrics.values[key]=estimate(unit,selected,real,labels)
                return metrics.values[key]
            ctx.enter_context(patch.object(final,'estimates',cached))
            if mod is not final and getattr(mod,'estimates',None) is estimate:
                ctx.enter_context(patch.object(mod,'estimates',cached))
        mod.execute('verify')


def read_bank(plot,path,h,ids):
    plot.require(plot.digest(path)==h,'Different dev feature archive')
    with np.load(path,allow_pickle=False) as f:
        a=f['features']
        meta=json.loads(str(f['provenance']))
        plot.require(f['ids'].tolist()==ids and a.dtype==np.float32 and a.shape==(len(ids),2048) and np.isfinite(a).all()
                     and meta['mode']=='clean' and meta['tf32'] is False,'Wrong Clean-FID matrix, precision or population')
    return a,meta


def collect_one(plot,metrics,kind,n,root,mod,points,intervals,pending,rejected):
    protocol=CASES[kind][0]+str(n)
    marker=root/'completion.json'
    if not marker.is_file():
        pending.append(dict(model='flux_dev',study=root.name,missing=[plot.rel(marker)]))
        return
    if mod is None:
        mod=importlib.import_module('flux_dev_floor_final5000')
    spec=plot.read(root/'protocol.json')
    verify_archive(mod,kind,n,spec,plot,metrics)
    done=plot.read(marker)
    select=root/'selection.json'
    sel=plot.read(select)
    plot.require(done['protocol_sha256']==plot.digest(root/'protocol.json') and done['selection_sha256']==plot.digest(select)
                 and done['implementation_sha256']==plot.digest(root/'implementation.json')
                 and (spec['model'],spec['steps'],spec['guidance'],spec['text_length'],spec['batch_size'],spec['resolution'])
                 ==('FLUX.1-dev',50,3.5,512,1,1024),'Mismatched native dev protocol or decision')
    prod=CASES[kind][1]
    parent_spec=spec if n==256 else plot.read(prod.OUT/'protocol.json')
    fit=sel if n==256 else plot.read(prod.OUT/'selection.json')
    winner=fit['winner']
    plot.require(winner==done['selected']==prod.choose(fit['scores']) and fit['n']==128,
                 'Different FID-selected dev physical candidate')
    proof=dict(status=done['status'],n=done['n'],selected=winner,source=plot.rel(marker),sha256=plot.digest(marker))
    if done['n']==0:
        plot.require(done['status']==('closed_unit' if n==256 else 'not_advanced') and done['advance'] is False
                     and (winner=='unit' if n==256 else not sel['advance'])
                     and done['new_quality_images']==done['new_timing_calls']==0 and not (root/'confirmation.json').exists(),
                     'Unexpected development or final observations after closure')
        rejected.append(dict(model='flux_dev',study=root.name,**proof))
        return proof
    score=root/'confirmation.json'
    report=plot.read(score)
    folder=root/('confirm256' if n==256 else 'ordinary')
    time=folder/'latency.json'
    clock=plot.read(time)
    run_file=(folder if n==256 else root)/'execution.json'
    ex=plot.read(run_file)
    manifest=plot.ROOT/(spec['cohorts']['confirm']['manifest'] if n==256 else spec['manifest']['path'])
    rows=plot.read(manifest); ids=[r['id'] for r in rows]
    manifest_sha=plot.digest(manifest)
    timed=plot.read(plot.ROOT/parent_spec['cohorts']['search']['manifest'])[:13]
    released=spec['checkpoint_sha256']
    deployed={'unit':'unit','selected':winner if n==256 else 'selected'}
    physical={role:ex['physical'][a] for role,a in deployed.items()}
    run=plot.digest(run_file)
    plot.require(len(set(ids))==len(rows)==n==done['n']==report['n'] and done['status']=='measured' and winner!='unit'
                 and report['selected']==winner and done['confirmation_sha256']==plot.digest(score)
                 and done['latency_sha256']==report['latency_sha256']==plot.digest(time) and report['run']==run==clock['run']
                 and report['selection_sha256']==ex['selection_sha256']==done['selection_sha256'] and ex['ordinary'] and ex['steps']==50
                 and ex['capability']==[12,0] and '5090' in ex['gpu'] and ex['checkpoint_sha256']==released
                 and report['median_seconds']==clock['median_seconds'] and set(report['scores'])==set(deployed.values())
                 and done['new_timing_calls']==26,'Changed measured dev scores, cohort, checkpoint or session')
    v.validate_timing(clock,list(deployed.values()),timed,run,v.timing_order(timed,list(deployed.values())))
    scope,style=FAMILY[kind]
    if n==256:
        plot.require(report['advance']==done['advance'] and report['advance']==(v.advances if kind=='V row' else floor.advance)(
                         winner,report['scores'],report['median_seconds']) and done['new_quality_images']==512
                     and set(report['feature_sha256'])==set(deployed.values())|{'reference'} and ex['cohort']==spec['cohorts']['confirm']
                     and manifest_sha==spec['cohorts']['confirm']['manifest_sha256'] and ex['arms']==list(deployed.values())
                     and all(report['physical'][a]==fit['physical'][a]==ex['physical'][a] for a in deployed.values()),
                     'Different dev validation selection, gate or physical study')
        c=report['selected_minus_unit']
        delta=c['full']['difference']
        bounds=c['approximate_t95']
        group_hash=v.objhash(c['omitted_indices']) if kind=='V row' else c['group_indices_sha256']
        sources={r:folder/'features'/(a+'.npz') for r,a in deployed.items()}
        real=folder/'features/reference.npz'
    else:
        route=plot.read(root/'source_route.json')
        plot.require(done['advance'] and sel['advance'] and sel['selected']==winner and done['new_quality_images']==done['reused_quality_images']==5000
                     and ex['ordered_rows_sha256']==v.row_hash(rows) and report['final_manifest_sha256']==manifest_sha
                     and report['source_route_sha256']==ex['source_route_sha256']==plot.digest(root/'source_route.json')
                     and physical==report['physical']==sel['physical'] and route['checkpoint_sha256']==released
                     and physical['unit']==fit['physical']['unit'] and physical['selected']==fit['physical'][winner]
                     and route['unit_physical']==physical['unit'] and route['fresh']==['selected'] and route['reused']==['unit']
                     and report['roles']==list(ROLES) and set(report['contrasts'])=={'selected_minus_unit'},'Changed final source route or dev winner')
        c=report['contrasts']['selected_minus_unit']; delta=c['delta']; bounds=c['approximate_t95']
        group_hash=report['group_sha256']
        sources={'unit':plot.ROOT/route['unit']['path'],'selected':plot.ROOT/report['fresh_proof']['feature']['path']}
        real=plot.ROOT/route['reference']['path']
    hashes=report['feature_sha256']
    ref_array,ref_meta=read_bank(plot,real,hashes['reference'],ids)
    ref_sha=matrix_sha(ref_array)
    ref_images=v.objhash(ref_meta['image_hashes'])
    plot.require(len(ref_meta['image_hashes'])==len(ids) and
                 (ref_sha==route['reference_array_sha256'] if n==5000 else ref_images==parent_spec['cohorts']['confirm']['reference_images_sha256']),
                 'Wrong reference features or source images')
    new=[]
    for role,arm_key in deployed.items():
        feature=sources[role]; sha=hashes[arm_key]
        array,_=read_bank(plot,feature,sha,ids)
        arr_sha=matrix_sha(array)
        if n==256:
            observed=v.fid_terms(array,ref_array)
            retained=report['scores'][arm_key]
            plot.require(set(retained)==set(observed) and all(math.isclose(retained[k],x,abs_tol=1e-7,rel_tol=1e-10)
                         for k,x in observed.items()), 'Different measured dev FID mean or covariance term')
        metadata=dict(physical=physical[role],scope=scope,winner=winner,checkpoint_sha256=released,trajectory='ordinary',
                      reference_array_sha256=ref_sha,reference_path=plot.rel(real),reference_sha256=hashes['reference'])
        candidate=(f'V row α={v.ALPHA[winner]:+d}' if kind=='V row' else 'FF floor '+{'p13':'2⁻¹³','p7':'2⁻⁷'}[winner])
        label='Official NVFP4' if role=='unit' else candidate
        arm=plot.Arm(feature,sha,report['scores'][arm_key]['fid'],dict(samples=clock['samples'][arm_key],median_seconds=clock['median_seconds'][arm_key]),
                     metadata,[role],role,label,'official' if role=='unit' else style)
        row=plot.development_row('flux_dev',protocol,arm,n,ids,manifest_sha,50,score,time,select)
        new.append(dict(row,feature_path=plot.rel(feature),feature_sha256=sha,feature_array_sha256=arr_sha,reference_array_sha256=ref_sha,
                        ordered_reference_images_sha256=ref_images,state_sha256=physical[role],checkpoint_sha256=released,
                        encoder_sha256=parent_spec['encoder_sha256'],trial_kind=kind))
    d=dict(model='flux_dev',protocol=protocol,contrast='selected_minus_unit',candidate='selected',baseline='unit',primary=True,
           difference=delta,approximate_t95=bounds,groups=8 if n==256 else 10,group_hash=group_hash,
           source=plot.rel(score),source_sha256=done['confirmation_sha256'])
    physical_panels(new,n); paired_for(new,[d])
    points.extend(new); intervals.append(d)
    return dict(proof,advance=done['advance'],selection_sha256=done['selection_sha256'],physical=physical,
                reference=plot.rel(real),reference_array_sha256=ref_sha,work=report['cost'] if n==256 else report['work'])


def collect(plot,metrics,points,intervals,pending,rejected):
    audits={}
    for kind,(p,producer,terminal,last) in CASES.items():
        for n,mod,root in ((256,producer,producer.OUT),(5000,terminal,producer.OUT.parent/last)):
            audit=collect_one(plot,metrics,kind,n,root,mod,points,intervals,pending,rejected)
            if audit is not None:
                audits[p+str(n)]=audit
    for n in (256,5000):
        physical_panels(points,n)
    return audits


def common_contrasts(plot,metrics,rows,paired,cohort,canonical,canonical_sha,read_bank_fn):
    result=[]
    for protocol in dict.fromkeys(r['protocol'] for r in rows):
        pair=[r for r in rows if r['protocol']==protocol]
        arms={r['method']:r for r in pair}
        source=[d for d in paired if d['model']=='flux_dev' and d['protocol']==protocol]
        plot.require(len(source)==1 and source[0]['source_sha256']==arms['selected']['score_sha256'],'Unbound common dev trial')
        ds=dict(source[0])
        if arms['selected']['reference_array_sha256']!=canonical_sha:
            ids=[r['id'] for r in cohort]; labels=final.groups(cohort)
            key='/'.join(('common-dev-physical',protocol,ds['source_sha256'],canonical_sha,ds['group_hash'],
                          *(arms[k]['feature_sha256'] for k in ROLES)))
            if key not in metrics.values:
                x=[read_bank_fn(plot,arms[k]['feature_path'],arms[k]['feature_sha256'],ids)[1] for k in ROLES]
                metrics.values[key]=final.estimates(*x,canonical,labels)['contrasts']['selected_minus_unit']
            changed=metrics.values[key]
            ds.update(difference=changed['delta'],approximate_t95=changed['approximate_t95'],reference='common_array_recomputed')
        else:
            ds['reference']='same_array'
        result.extend(paired_for(pair,[ds]))
    return result
