"""Report actual-FID secants versus straight-through gradients on a shared ordinary FID400 panel."""
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

import pixart_gain_finite_difference as fd
from plot_pixart_gated400 import contrast
from plot_pixart_trajectory import PANEL as PARENT


PANEL = 'pixart_secant400'
TITLE = 'PixArt-Σ · actual FID finite differences vs full-trajectory straight-through gradients'
LABELS = ['secant', fd.CENTER, 'full']
NAMES = {'secant':'FID secant',fd.CENTER:'Grid center','full':'Full STE'}
STYLES = {'secant':'stable',fd.CENTER:'gain','full':'local'}


def stage_costs(plot, root):
    """Report accumulated elapsed time only for a complete ledger of closed attempts."""
    out = {}
    for stage in ('fit','compare','search','confirm'):
        attempts = []
        for path in sorted((root/'attempts').glob(stage+'-*.json')):
            v=plot.read(path)
            started=datetime.fromisoformat(v['started'])
            if v.get('open') is False:
                seconds=v['elapsed_seconds']
                plot.require(np.isfinite(seconds) and seconds>=0 and datetime.fromisoformat(v['finished'])>=started
                             and isinstance(v['result_exists'],bool), 'Invalid closed secant stage timing')
            else:
                plot.require(v.get('open') is True and 'elapsed_seconds' not in v,'Invalid open secant stage timing')
                seconds=None
            attempts.append(dict(source=plot.rel(path),sha256=plot.digest(path),elapsed_seconds=seconds,
                                 result_exists=v.get('result_exists')))
        known=[a['elapsed_seconds'] for a in attempts if a['elapsed_seconds'] is not None]
        sequence=[Path(a['source']).name for a in attempts]
        complete=sequence==[f'{stage}-{j:04d}.json' for j in range(len(sequence))] and attempts and attempts[-1]['result_exists']
        out[stage]=dict(attempts=attempts,seconds=sum(known) if attempts and complete and len(known)==len(attempts) else None)
    return out


def gradient_evidence(plot, spec, rows, impl):
    sha, read, ck = plot.digest,plot.read,plot.require
    root, origin = fd.OUT/'fit', fd.parent.OUT/'fit'
    lock, ex = read(root/'completion.json'),read(root/'execution.json')
    peer, comp = read(origin/'completion.json'),read(root/'ste_comparison.json')
    center=spec['center']
    params={fd.BASE:[0.,0.],fd.CENTER:center,**fd.probes(center)}
    _,aliases,physical=fd.parent.packed_weights(params)
    arms=list(dict.fromkeys(aliases[k] for k in fd.PROBES))
    if not ex['reuse_parent_center'] and aliases[fd.CENTER] not in arms:
        arms.append(aliases[fd.CENTER])
    run=sha(root/'execution.json')
    real=fd.training_reference(rows)
    ck(ex['impl']==impl and ex['stage']=='fit' and ex['fixed_down'] is True and ex['scorer']==spec['scorer']
       and ex['manifest']==lock['fit_manifest']==spec['panels']['fit']['manifest']
       and ex['parent_impl']==sha(fd.parent.OUT/'implementation.json') and ex['arms']==arms
       and ex['aliases']==aliases and ex['physical']==lock['physical']==physical and lock['run']==run
       and lock['reused_parent_center']==ex['reuse_parent_center']
       and lock['physical_probe_images']==len(set(aliases[k] for k in fd.PROBES))*len(rows)
       and peer['features']==lock['center_features'] and abs(peer['fid']-lock['center_fid'])<1e-7
       and lock['native_validation']['layers']==280 and comp['parent_fit']==sha(origin/'completion.json')
       and comp['secant_fit']==sha(root/'completion.json')
       and lock['real_features']==fd.sha_tensor(torch.from_numpy(real)),
       'Actual FID secant and straight-through fit sources do not match')
    schedule=fd.grid.orders(rows,arms,'supplement/physical-secants/fit')
    images=[fd.grid.row_images(root,row,schedule[row['id']],run) for row in rows]
    ck(lock['ordered_receipts_sha256']==fd.objhash(images) and set(lock['endpoint_features'])==set(fd.PROBES),
       'Physical secant probe image receipts changed')
    if ex['reuse_parent_center']:
        pngs=fd.center_images(rows,ex['parent_impl'],ex['embeddings'])
        ck(pngs is not None and fd.objhash([sha(p) for p in pngs])==ex['reused_center_image_sha256'],
           'Shared center images changed')
    else:
        pngs=[root/'images'/aliases[fd.CENTER]/(r['filename']+'.png') for r in rows]
    center_archive=fd.parent.OUT/'fit_center_features.npz'
    frozen=read(fd.parent.OUT/'fit_center_features.json')
    ids,center_features,meta=plot.feature_data(center_archive)
    expected=dict(spec['scorer'],source='fixed-order native PixArt center',protocol=sha(fd.parent.OUT/'protocol.json'),
                  gains=center,image_hashes=[sha(p) for p in pngs])
    ck(ids.tolist()==[r['id'] for r in rows] and meta==frozen['source']==expected
       and frozen['archive_sha256']==sha(center_archive) and center_features.dtype==np.float32
       and frozen['features_sha256']==lock['center_features']==fd.sha_tensor(torch.from_numpy(center_features)),
       'Shared fit center feature archive differs from the center actually used')
    center_fid,cot=fd.objective(center_features,real)
    ck(abs(center_fid-lock['center_fid'])<1e-7,'The shared center archive gives a different training FID')
    terms=lock['endpoint_fids']
    ck(set(terms)==set(lock['endpoint_archives'])==set(fd.PROBES) and np.isfinite(list(terms.values())).all(),
       'Incomplete four-point secant fit')
    endpoints={}
    recomputed={}
    for key in fd.PROBES:
        a=aliases[key]
        path=root/'features'/(a+'.npz')
        ids,x,meta=plot.feature_data(path)
        expected=dict(spec['scorer'],run=run,source=a,physical_sha256=physical[a],
                      ordered_receipts_sha256=lock['ordered_receipts_sha256'],
                      image_hashes=[sha(root/'images'/a/(r['filename']+'.png')) for r in rows])
        ck(ids.tolist()==[r['id'] for r in rows] and meta==expected and x.dtype==np.float32
           and lock['endpoint_archives'][key]==sha(path) and lock['endpoint_features'][key]==fd.sha_tensor(torch.from_numpy(x)),
           'Physical secant probe feature archive differs from its realized checkpoint or PNGs')
        endpoints[key]=x
        recomputed[key]=fd.fid_terms(x,real)['fid']
        ck(abs(recomputed[key]-terms[key])<1e-7, 'Physical endpoint training FID disagrees with its feature bank')
    g_actual,p_actual=fd.secants(recomputed,endpoints,cot)
    g=[(terms[b]-terms[a])/(2*fd.H) for a,b in (fd.PROBES[:2],fd.PROBES[2:])]
    p=lock['projected_feature_secant']['components']
    ck(np.allclose(g_actual,g,rtol=0,atol=1e-7) and np.allclose(p_actual,p,rtol=0,atol=1e-7)
       and lock['projected_feature_secant']==fd.vector_stats(p) and lock['two_secants_cosine']==fd.cosine(g,p),
       'Secant components disagree with the endpoint features and common FID cotangent')
    gradients={'fid_secant':g,'feature_secant':p,
               **{k:peer[k+'_gradient'] for k in fd.parent.FAMILIES}}
    costs=['synthesis_seconds_this_attempt','feature_and_solver_seconds_this_attempt','fit_wall_seconds_this_attempt']
    ck(lock['fid_secant']==fd.vector_stats(g) and comp['vectors']=={k:fd.vector_stats(v) for k,v in gradients.items()}
       and lock['points']==fd.candidate_points(center,g) and all(np.isfinite(lock[k]) and lock[k]>=0 for k in costs)
       and comp['secant_fit_wall_seconds_this_attempt']==lock[costs[-1]]
       and np.isfinite(peer['session_wall_seconds']) and peer['session_wall_seconds']>=0
       and comp['parent_fit_reported_seconds']==peer['session_wall_seconds'],
       'Reported secant, STE direction, proposals or observed fit time changed')
    cosine=fd.cosine(g,peer['full_gradient'])
    expected_comparisons={f'{k}_vs_{m}':dict(cosine=fd.cosine(gradients[k],gradients[m]),
                sign_agreement=(np.sign(gradients[k])==np.sign(gradients[m])).tolist())
                for k in ('fid_secant','feature_secant') for m in fd.parent.FAMILIES}
    ck(comp['comparisons']==expected_comparisons,
       'Physical secant/full STE direction comparison changed')
    return lock['points'], dict(fit_sha256=sha(root/'completion.json'),comparison_sha256=sha(root/'ste_comparison.json'),
        center_fid=lock['center_fid'],endpoint_fids=terms,endpoint_archives=lock['endpoint_archives'],
        center_archive=frozen['archive_sha256'],secant_vs_full_cosine=cosine,components=gradients,
        probe_images=lock['physical_probe_images'],reused_center_images=bool(ex['reuse_parent_center']),
        fit_attempt_seconds={k:lock[k] for k in costs},ste_fit_session_seconds=peer['session_wall_seconds'])


def stage_banks(plot, stage, spec, rows, labels, params, impl, selected):
    """Recompute each score on the common parent reference using physical PNG/feature bindings."""
    read,ck,sha=plot.read,plot.require,plot.digest
    folder=fd.OUT/stage
    path=folder/('selection.json' if stage=='search' else 'completion.json')
    report,ex=read(path),read(folder/'execution.json')
    run=sha(folder/'execution.json')
    peer, prior, known, old=fd.verified_peer(stage,spec,rows,ex['embeddings'])
    _,_,hashes=fd.parent.packed_weights(params)
    mapping, needed = fd.routing(labels,hashes,known)
    fit=sha(fd.OUT/'fit/completion.json')
    ck(ex['impl']==impl and ex['fit']==report['fit']==fit and ex['selection']==selected and report['points']==params
       and ex['manifest']==spec['panels'][stage]['manifest'] and ex['physical']==report['physical']==hashes
       and ex['parent_result']==report['parent_result']==sha(old) and ex['parent_execution']==sha(old.parent/'execution.json')
       and ex['mapping']=={k:list(v) for k,v in mapping.items()} and ex['generated']==needed and ex['fixed_down'] is (stage=='search')
       and report['n']==len(rows) and report['run']==run and report['new_images']==len(rows)*len(needed)
       and report['reference_sha256']==prior['feature_sha256']['reference'] and set(report['sources'])==set(labels)
       and set(report['scores'])==set(labels),'Changed finite-difference source or physical routing')
    banks={}; files={}
    extra,local={},{}
    y=peer['reference']
    drift=None
    if needed:
        extra,local=fd.grid.measure(folder,rows,needed,run,spec['scorer'],deployment=None)
        canonical=y.astype(np.float64)
        delta=extra['reference'].astype(np.float64)-canonical
        drift=dict(new_reference_sha256=local['feature_sha256']['reference'],
                   canonical_reference_sha256=prior['feature_sha256']['reference'],max_abs=float(np.abs(delta).max()),
                   max_row_relative_l2=float(np.max(np.linalg.norm(delta,axis=1)/np.maximum(np.linalg.norm(canonical,axis=1),1e-12))))
    ck(report['reference_repeat']==drift, 'Repeated reference features differ from their reported drift')
    for name,(source,a) in mapping.items():
        matrix,summary,p= (peer,prior,old.parent) if source=='parent' else (extra,local,folder)
        files[name]=p/'features'/(a+'.npz')
        h=summary['feature_sha256'][a]
        ck(report['sources'][name]==dict(dataset=source,arm=a,physical=hashes[name],feature_sha256=h,
                                         relative_features=str(files[name].relative_to(fd.parent.ROOT))),
           'Secant feature path or physical checkpoint differs')
        banks[name]=h,matrix[a]
        measured=fd.fid_terms(matrix[a],y)
        ck(set(measured)==set(report['scores'][name]) and all(abs(report['scores'][name][k]-v)<1e-7 for k,v in measured.items()),
           'Reported secant comparison differs from the common-reference FID')
    return report, banks, files, (report['reference_sha256'],y), hashes


def collect(plot,metrics,points,intervals,pending):
    root=fd.OUT
    read,sha,check=plot.read,plot.digest,plot.require
    done,reg=root/'confirm/completion.json',root/'protocol.json'
    if not done.is_file():
        pending.append(dict(model='pixart',study=root.name,missing=[plot.rel(done)],
                            **({'protocol_sha256':sha(reg)} if reg.is_file() else {})))
        return None
    spec,panels=fd.load()
    p=read(reg)['design']
    impl=root/'implementation.json'
    bound=read(impl)
    parent_points={r['method']:r for r in points if r['protocol']==PARENT and r['model']=='pixart'}
    check(bool(parent_points) and p['parent_impl']==sha(fd.parent.OUT/'implementation.json') and
          p['parent_protocol']==sha(fd.parent.OUT/'protocol.json') and p['panels']==spec['panels']
          and p['center']==spec['center'] and p['scorer']==spec['scorer'] and p['calibration']==spec['calibration']
          and p['probe_step']==fd.H and p['radii']==fd.RADII and p['physical_probes']==fd.probes(spec['center'])
          and p['real_fit2500_sha256']==spec['real2500'] and p['center_physical_search']==spec['grid_selection']
          and bound['protocol']==sha(reg) and bool(bound['sources'])
          and all(sha(fd.parent.ROOT/k)==v for k,v in bound['sources'].items()),'Changed secant objective or parent study')
    fit,budget=gradient_evidence(plot,spec,panels['fit'],sha(impl))
    selected=root/'search/selection.json'
    s,*_=stage_banks(plot,'search',spec,panels['search'],list(fd.OPTIONS),fit,sha(impl),None)
    winner=fd.winner(s['scores'])
    ste=read(fd.parent.OUT/'search/selection.json')
    full=ste['winners']['full']
    check(s['winner']==winner and s['gains']==fit[winner] and abs(s['secant_minus_full']-
          (s['scores'][winner]['fid']-ste['scores'][ste['aliases'][full]]['fid']))<1.e-7,
          'Changed measured FID100 secant or full-STE winner')
    params=dict(fit,secant=fit[winner],full=ste['points'][full])
    cohort=panels['confirm']
    end,banks,files,ref,physical=stage_banks(plot,'confirm',spec,cohort,LABELS,params,sha(impl),sha(selected))
    rec=root/'confirm/execution.json'
    run=sha(rec)
    clock=root/'confirm/latency.json'
    t=read(clock)
    representative={}
    for k in LABELS:
        representative.setdefault(physical[k],k)
    roles={k:representative[physical[k]] for k in LABELS}
    arms=list(representative.values())
    fd.grid.validate_timing(t,arms,cohort,run,fd.grid.timing_order(cohort,arms))
    check(end['status']=='measured' and end['selection']==sha(selected) and end['latency']==sha(clock)
          and end['seconds']=={k:t['median_seconds'][a] for k,a in roles.items()}
          and set(end['contrasts'])=={fd.CENTER,'full'},'Changed co-timed ordinary secant FID400 comparison')
    for a in arms:
        same=[k for k,v in roles.items() if v==a]
        source=end['sources'][a]
        parent_arm=source['arm']
        if source['dataset']=='parent':
            check(parent_arm in parent_points and abs(parent_points[parent_arm]['fid']-end['scores'][a]['fid'])<1.e-7,
                  'Reused ordinary FID differs from its verified parent')
        stats=dict(trajectory='ordinary',search_fixed_reduction=True,gains=params[a],packed_sha256=physical[a],
                   generation_source=source['dataset'],feature_source=source['relative_features'],timing_session=run,
                   native_projections=280,total_projections=280)
        label=NAMES[a] if len(same)==1 else ' = '.join({'secant':'Secant',fd.CENTER:'Center','full':'STE'}[k] for k in same)
        arr=plot.Arm(files[a],banks[a][0],end['scores'][a]['fid'],dict(samples=t['samples'][a],median_seconds=t['median_seconds'][a]),
                     stats,same,a,label,STYLES[a])
        row=plot.development_row('pixart',PANEL,arr,400,[r['id'] for r in cohort],spec['panels']['confirm']['manifest'],20,done,clock,selected)
        points.append(dict(row,native_projection_count=280,total_projection_count=280))
    groups=fd.groups(cohort)
    for k in (fd.CENTER,'full'):
        rows=contrast(plot,metrics,PANEL,'secant_minus_'+k,roles['secant'],roles[k],banks['secant'],banks[k],ref,groups,
                      end['contrasts'][k],done,False)
        intervals.append(dict(rows,speedup_vs_control=end['seconds'][k]/end['seconds']['secant']))
    return dict(**budget,unique_search_images=s['new_images'],unique_confirm_images=end['new_images'],
                stages=stage_costs(plot,root),search_sha256=sha(selected),confirm_sha256=sha(done))
