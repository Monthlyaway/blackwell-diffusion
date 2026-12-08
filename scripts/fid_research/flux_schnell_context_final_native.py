"""Reuse the frozen ordinary T5 deployment on the separate FLUX-schnell final panel."""

import numpy as np

import flux_schnell_context_native as native
import flux_context_gain as fit
from compare_flux_supervisors import row_hash
from pixart_kv_fid_search import benchmark, row_images, timing_order, validate_timing
from search_fid_features import digest

ROOT = native.ROOT
OUT = ROOT/'results/flux/context_gain_final5000_v1'
read, require = native.read, native.require


def conditions(rows,timed,params):
    w,b,info = fit.read_weights('schnell',full=False)
    require(info == params['checkpoint'], 'Different native context projection')
    mean,h,_,proof = fit.gather('schnell',rows+timed,w,b,info)
    error,cost = fit.check_fold(mean,h,params['fit']['model'],params['folded'])
    return dict(selection=digest(fit.OUT/'selection.json'),ids=[r['id'] for r in rows+timed],
                mean_sha256=proof['mean_sha256'],maximum_fold_error=error,
                conditions=proof['rows'],predicted_cost=cost.tolist(),adaptive=(cost<0).tolist())


def generate(rows,timed,params,new_arms,execution,*,verify):
    require(new_arms in (['adaptive'],['adaptive','challenger']) and len(timed)==13, 'Invalid deployment arms or clock')
    require(execution==digest(OUT/'execution.json') and read(OUT/'decision.json')['advance_final5000'], 'Unqualified run')
    routes = read(OUT/'routes.json')
    require(routes['ids'] == [r['id'] for r in rows+timed] == [r['id'] for r in routes['conditions']]
            and routes['selection'] == digest(fit.OUT/'selection.json')
            and np.isfinite(routes['predicted_cost']).all()
            and np.array_equal(np.asarray(routes['predicted_cost'])<0,routes['adaptive'])
            and read(OUT/'execution.json')['routes'] == digest(OUT/'routes.json'), 'Changed final routes')
    folder = OUT/'ordinary'
    folder.mkdir(parents=True,exist_ok=True)
    session = None
    live = None
    if not verify:
        session = native.session()
        live = native.Deployment(read(fit.design_path('schnell')),params)
        live.capture_condition = True
        native.sealed(folder/'sessions'/(session+'.json'),dict(run=execution,session=session,runtime=live.runtime()))
    receipts, sessions = [],set()
    for i,r in enumerate(rows):
        high,cost = routes['adaptive'][i],routes['predicted_cost'][i]
        condition = routes['conditions'][i]['t5_bf16_sha256']
        receipt,owner = native.physical_row(folder,r,high,cost,condition,execution,live,session)
        receipts.append(receipt)
        sessions.add(owner)
        if 'challenger' in new_arms:
            receipts.append(row_images(folder/'fixed',r,['challenger'],execution,live))
        if live is not None and (i+1)%100 == 0:
            print('schnell T5 final ordinary',i+1,'/',len(rows),flush=True)
    names = {r['filename'] for r in rows}
    for path in [folder/'rows',folder/'images/adaptive']+(
            [folder/'fixed/rows',folder/'fixed/images/challenger'] if 'challenger' in new_arms else []):
        ext = '*.json' if path.name=='rows' else '*.png'
        require({p.stem for p in path.glob(ext)} == names, 'Unexpected final files in '+str(path))
    for owner in sessions:
        record = read(folder/'sessions'/(owner+'.json'))
        require(record['run']==execution and record['session']==owner, 'Incompatible ordinary session')
    # The three arms share a single complete synchronized clock even after a generation restart.
    clock_path = OUT/'latency.json'
    if not clock_path.exists():
        require(live is not None,'Missing archived clock')
        trial = folder/'clock'/session
        trial.mkdir(parents=True,exist_ok=True)
        live.capture_condition,live.trace = False,[]
        benchmark(trial,live,timed,native.ARMS,execution)
        trace = live.trace
        require(len(trace)==len(timed),'Incomplete measured online route trace')
        native.sealed(clock_path,dict(**read(trial/'latency.json'),session=session,raw_sha256=digest(trial/'latency.json'),
                                      measured_routes=trace))
    clock = read(clock_path)
    trial = folder/'clock'/clock['session']
    source = read(trial/'latency.json')
    require(clock['raw_sha256'] == digest(trial/'latency.json') and all(clock[k]==v for k,v in source.items())
            and read(folder/'sessions'/(clock['session']+'.json'))['run']==execution,'Changed interleaved clock')
    validate_timing(source,native.ARMS,timed,execution,timing_order(timed,native.ARMS))
    for i,(trace,row) in enumerate(zip(clock['measured_routes'],timed,strict=True),len(rows)):
        native.check_route(trace,row,routes['adaptive'][i],routes['predicted_cost'][i])
    pngs = {'adaptive':[folder/'images/adaptive'/(r['filename']+'.png') for r in rows]}
    if 'challenger' in new_arms:
        pngs['challenger'] = [folder/'fixed/images/challenger'/(r['filename']+'.png') for r in rows]
    proof = dict(run=execution,n=len(rows),new_arms=new_arms,new_images={a:len(rows) for a in pngs},
                 high_gain_count=sum(routes['adaptive'][:len(rows)]),routes_sha256=digest(OUT/'routes.json'),
                 ordered_row_receipts_sha256=row_hash(receipts),generation_sessions={
                     tag:digest(folder/'sessions'/(tag+'.json')) for tag in sorted(sessions)},
                 clock_session=clock['session'],clock_sha256=digest(clock_path))
    native.sealed(OUT/'generation.json',proof)
    return pngs,proof
