"""Average exact FID replacement supervision across independent native FLUX-schnell renderings."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
import torch

from atomic_metadata import atomic_write_text
from audit_next_round_data import lexical
from blackwell_quant.runtime import encode_manifest
import flux_schnell_repeat_diagnostic as diag
from flux_schnell_prompt_verify import fit_check
from paired_fid_sensitivity import paired_sensitivity
from pixart_poll_winner import store_result
from verify_deployment_table import gaussian_fid
from verify_flux_prompt_gain import digest, read, require

ROOT,OUT,ctx,native = diag.ROOT,diag.OUT,diag.FIT,diag.native
frame = native.clock
TRAIN,HOLD = ctx.TRAIN,ROOT/'results/flux_dev/pooled_fid_v1/new_fit128.json'
ARMS = ['unit','challenger']
METHODS = ('prior','fresh','average')


def source():
    return read(native.DESIGN),read(ctx.OUT/'selection.json')['models']['schnell']


def protocol():
    path=OUT/'protocol.json'
    if path.exists():
        spec=read(path)['plan']
        require(all(digest(ROOT/p)==sha for p,sha in spec['sources'].items()), 'Changed registered input')
        return spec
    inputs=[Path(__file__),Path(diag.__file__),Path(native.__file__),Path(frame.__file__),Path(ctx.__file__),
            Path(ctx.policy.__file__),Path(gaussian_fid.__code__.co_filename),Path(paired_sensitivity.__code__.co_filename),
            Path(fit_check.__code__.co_filename),TRAIN,HOLD,ctx.REAL, native.EXPLORE,native.HOLDOUT,native.FINAL,
            ctx.REAL.parent/'manifest.json',ctx.OUT/'selection.json',ctx.OUT/'schnell_train_projected.npz',
            ctx.OUT/'portable_schnell_train.json',ctx.DONOR['schnell']/'train_sources.json',
            ctx.DONOR['schnell']/'train_features.npz',native.DESIGN,native.OUT/'native_protocol.json',
            OUT/'diagnostic.json',OUT/'diagnostic_features.npz']
    registry=read(OUT/'diagnostic.json')['training_render_survey']
    extras=[r['endpoint'] for r in registry if r.get('distinct_render')]
    require(extras==['unit'], 'Reconsider design if an authenticated complete independent pair exists')
    train,hold=read(TRAIN),read(HOLD)
    require(len(train)==len(hold)==128,'Expected 128 paired prompts per stage')
    for key in (lambda r:r['id'],lambda r:lexical(r['prompt']),lambda r:digest(Path(r['reference_image']))):
        test=set(map(key,hold))
        require(len(test)==len(hold) and all(test.isdisjoint(map(key,rows)) for rows in
                (train,read(native.EXPLORE),read(native.HOLDOUT),read(native.FINAL),read(ctx.REAL.parent/'manifest.json'))),
                'Independent evaluation overlaps fit, exploratory, common2000/5000 or real anchor')
    require(not any(OUT.glob('*/execution.json')) and not (OUT/'selection.json').exists(),
            'Bind the experiment before generating fresh training or holdout images')
    first_hold=hold[0]['filename']+'.png'
    require(not any((ROOT/'results/flux').rglob(first_hold)), 'A previously generated schnell holdout prompt was found')
    spec=dict(sources={diag.location(p):digest(p) for p in inputs},
              training='Original128, fresh full unit and FF x1.0625 render of the same prompts/seeds. '
                       'Use one ordinary SVD32 model. Preserve the earlier paired native unit/high PNG banks, '
                       'use each rendering pair as a separate noise realization.',
              supervision='For each replicate and every four-fold train subset recompute symmetric single-image '
                  'replacement differences between its own unit and high FID against the fixed real2500; '
                  'mean the two cost vectors, with equal weights and no pooling across banks. Use original '
                  'projected-T5 inputs, same ridge and folds. Fit fresh-only and average. Preserve prior model. '
                  'OOF choice from unit, challenger, adaptive in that order using mean of separate OOF image '
                  'FIDs for average, its own OOF image FID for fresh. Report per-replicate OOF scores.',
              evaluation='Independent 128 MJHQ prompts previously allocated to FLUX.1-dev. Freeze all three '
                  'schnell models before opening any endpoint PNG on this panel. Generate paired ordinary static '
                  'unit and high from one schnell checkpoint with 4 steps; compute each fixed adaptive route '
                  'and its training-selected rule by rowwise selection. Common 128 matched JPEG features. '
                  'Primary contrast average-adaptive minus prior-adaptive. Prespecified comparisons against '
                  'fresh-adaptive and both static endpoints. Eight paired groups of 16 using seed 20261208. '
                  'No independent latency for offline rowwise selection.',
              split=diag.location(HOLD),train=diag.location(TRAIN),anchor=diag.location(ctx.REAL),
              points={'unit':[1.,1.],'challenger':[1.,1.0625]},folds=ctx.policy.folds([r['id'] for r in train]).tolist(),
              hardware='RTX 5090 SM120, 304 fused NVFP4 rank32 groups, 152 FF up matrices, batch 1 1024px '
                       'four steps CFG 0, cached BF16 T5 of length 256.',extra_prior_matched_replicates=extras)
    ctx.timestamp(path,'registered_utc',{'plan':spec})
    return spec


def generate(stage,write):
    rows=read(TRAIN if stage=='train' else HOLD)
    folder=OUT/(stage+'128')
    design,params=source()
    previous={'registration':digest(OUT/'protocol.json')}
    if stage=='holdout':
        previous['selection']=digest(OUT/'selection.json')
    execution=folder/'execution.json'
    native.sealed(execution,dict(**previous,manifest=digest(TRAIN if stage=='train' else HOLD),arms=ARMS,
                  checkpoint=design['source']['official']['native_checkpoint_sha256'],
                  source=design['source']['custom']['state_fingerprint'],order=frame.orders(rows,ARMS,'masked-kv/'+folder.name)))
    run=digest(execution)
    marker=OUT/(stage+'_generation.json')
    live=None
    if write and not marker.exists():
        from os import environ
        require({k:environ.get(k) for k in design['feature_policy']['blas_thread_environment']}==
                design['feature_policy']['blas_thread_environment'], 'Use the registered feature environment')
        native.exclusive()
        encode_manifest('flux',rows)
        if stage=='holdout':
            route_holdout(rows)
        live=native.Deployment(design,params)
        ident=native.session()
        native.sealed(folder/'sessions'/(ident+'.json'),dict(run=run,runtime=live.runtime()))
    banks,report=frame.measure(folder,rows,ARMS,run,design['feature_policy'],live)
    sessions={p.stem:digest(p) for p in sorted((folder/'sessions').glob('*.json'))}
    require(sessions and all(read(folder/'sessions'/(s+'.json'))['run']==run for s in sessions),
            'Missing generation provenance')
    if stage=='train':
        old=read(ctx.DONOR['schnell']/'train_sources.json')['rows']
        repeated={}
        for a in ARMS:
            new=[folder/'images'/a/(row['filename']+'.png') for row in rows]
            origins=[r['images'][a] for r in old]
            require(all(not p.samefile(ROOT/item['image']) for p,item in zip(new,origins,strict=True)),
                    'Fresh replicate points to the original file')
            repeated[a]=sum(digest(p)==item['image_sha256'] for p,item in zip(new,origins,strict=True))
        report['identical_original_pngs']=repeated
    store_result(marker,dict(**report,sessions=sessions))
    return rows,banks


def fit_replicates(text,banks,real,ids):
    """Apply the same regression to each within-render FID objective and to their arithmetic mean."""
    n=len(ids)
    text=np.asarray(text,dtype=np.float64)
    require(len(banks)==2 and text.shape[0]==n and len(set(ids))==n, 'Need two complete paired realizations')
    real_cache=ctx.policy.FixedReference(real)
    operators=[]
    for unit,high in banks:
        require(unit.shape==high.shape and len(unit)==n, 'Incomplete physical pair')
        operators.append(real_cache.bind(np.vstack([unit,high])))
    labels=ctx.policy.folds(ids)
    rows=np.arange(n)
    oof={k:np.zeros(n) for k in METHODS}
    results={}
    for fold in [0,1,2,3,None]:
        train=rows if fold is None else rows[labels!=fold]
        costs=[ctx.policy.replacement_costs(op,train,train+n) for op in operators]
        vectors={'prior':costs[0][0],'fresh':costs[1][0],'average':(costs[0][0]+costs[1][0])/2}
        for name,y in vectors.items():
            model=ctx.policy.fit_linear(text[train],y)
            if fold is not None:
                oof[name][labels==fold]=ctx.policy.response(text[labels==fold],model)
                continue
            adaptive=oof[name]<0
            choices=dict(unit=rows,challenger=rows+n,adaptive=np.where(adaptive,rows+n,rows))
            metrics=[{a:op.fid(idx) for a,idx in choices.items()} for op in operators]
            objective=metrics[0] if name=='prior' else metrics[1] if name=='fresh' else {
                      a:float((metrics[0][a]+metrics[1][a])/2) for a in choices}
            results[name]=dict(model=model,labels=y.tolist(),oof_predicted_cost=oof[name].tolist(),oof_counts=int(adaptive.sum()),
                               replicate_oof=metrics,oof_scores=objective,winner=min(objective,key=objective.get),
                               folds=labels.tolist())
            if name!='average':
                idx=int(name=='fresh')
                results[name]['forward_delta']=costs[idx][1].tolist()
                results[name]['reverse_delta']=costs[idx][2].tolist()
    return results


def training_data(rows):
    ids=[r['id'] for r in rows]
    sources=ctx.DONOR['schnell']/'train_sources.json'
    old_ids,old=ctx.schnell_bank('train',digest(sources),len(ids))
    receipt=read(ctx.OUT/'portable_schnell_train.json')
    path=ctx.OUT/'schnell_train_projected.npz'
    require(old_ids==ids and digest(path)==receipt['matrix_sha256'],'Changed training conditions')
    with np.load(path,allow_pickle=False) as f:
        require(f['ids'].tolist()==ids,'Training prompt order differs')
        h=f['projected']
    with np.load(ctx.REAL,allow_pickle=False) as f:
        real=f['features']
    return ids,h,real,old


def validate_fits(results,ids,text,real,replicates):
    # Independent QR and unsquared SVD check for every replacement and every OOF ridge fit.
    audits={}
    for name,bank in zip(('prior','fresh'),replicates,strict=True):
        m=results[name]
        choice=dict(**m,symmetrized_cost=m['labels'],oof_challenger_count=m['oof_counts'])
        audits[name]=fit_check(choice,ids,{**bank,'pooled_clip':text},real)
    average=results['average']
    for key in ('labels','oof_predicted_cost'):
        expected=(np.array(results['prior'][key])+np.array(results['fresh'][key]))/2.
        require(np.allclose(expected,average[key],rtol=0,atol=1e-8), 'Average cost or fold-specific predictions differ')
    for k in ('weights','intercept'):
        expected=(np.asarray(results['prior']['model'][k])+np.asarray(results['fresh']['model'][k]))/2.
        require(np.allclose(expected,average['model'][k],rtol=0,atol=1e-8), 'Average ridge coefficients differ')
    mask=np.array(average['oof_predicted_cost'])<0
    screens=[]
    for bank in replicates:
        routed=np.where(mask[:,None],bank['challenger'],bank['unit'])
        screens.append({k:gaussian_fid(x,real) for k,x in [('unit',bank['unit']),('challenger',bank['challenger']),('adaptive',routed)]})
    independent={k:np.mean([screen[k] for screen in screens]) for k in screens[0]}
    require(min(independent,key=independent.get)==average['winner'] and all(
            abs(v-average['oof_scores'][k])<1e-7 for k,v in independent.items()),'Different average training image FID')
    return audits


def fit_models():
    rows,new=generate('train',False)
    ids,h,real,old=training_data(rows)
    result=fit_replicates(h,[(d['unit'],d['challenger']) for d in (old,new)],real,ids)
    audits=validate_fits(result,ids,h,real,[old,new])
    _,prior=source()
    require(np.allclose(new['reference'],old['reference'],rtol=1e-4,atol=1e-3),'Changed training JPEGs')
    w,b,info=ctx.read_weights('schnell',full=False)
    require(info==prior['checkpoint'],'Different T5 projection')
    for k,m in result.items():
        if k=='prior':
            frozen=prior['fit']
            require(frozen['folds']==m['folds'] and frozen['winner']==m['winner'] and all(
                    np.allclose(frozen[a],m[c],rtol=0,atol=1e-7) for a,c in
                    [('symmetrized_cost','labels'),('oof_predicted_cost','oof_predicted_cost')]) and
                    np.allclose(frozen['model']['weights'],m['model']['weights'],atol=1e-8,rtol=0),
                    'Earlier T5 objective failed reproduction')
            m['model']=frozen['model']
        m['folded']=ctx.fold_model(w.double().numpy(),b.double().numpy(),m['model'])
        if k=='prior':
            require(np.allclose(m['folded']['weights'],prior['folded']['weights'],atol=1e-8,rtol=0),
                    'Original T5 folded projection changed')
            m['folded']=prior['folded']
    cost=np.array([result[k]['labels'] for k in ('prior','fresh')])
    summ=dict(cost_spearman=float(spearmanr(*cost).statistic),cost_same_sign=int(np.sum((cost[0]<0)==(cost[1]<0))),
              unit_repeat_l2_median=float(np.median(np.linalg.norm(old['unit'].astype(float)-new['unit'],axis=1))),
              high_repeat_l2_median=float(np.median(np.linalg.norm(old['challenger'].astype(float)-new['challenger'],axis=1))))
    store_result(OUT/'selection.json',dict(protocol=digest(OUT/'protocol.json'),generation=digest(OUT/'train_generation.json'),
                 methods=result,n=len(rows),paired_noise=summ,independent_svd_audits=audits))
    return result


def route_holdout(rows):
    path=OUT/'holdout_routes.json'
    if not path.exists():
        require(not (OUT/'holdout128/rows').exists(), 'Freeze routes before opening holdout images')
    prior=read(ctx.OUT/'selection.json')['models']['schnell']
    selection=read(OUT/'selection.json')
    require(selection['protocol']==digest(OUT/'protocol.json') and
            selection['generation']==digest(OUT/'train_generation.json'),'Different training fit')
    w,b,info=ctx.read_weights('schnell',full=False)
    require(info==prior['checkpoint'],'Wrong native T5 projection')
    mean,h,_,proof=ctx.gather('schnell',rows,w,b,info)
    decisions={}
    costs={}
    for name,m in selection['methods'].items():
        _,cost=ctx.check_fold(mean,h,m['model'],m['folded'])
        mask=cost<0
        costs[name]=cost.tolist()
        selected=mask if m['winner']=='adaptive' else np.full(len(rows),m['winner']=='challenger',dtype=bool)
        for tag,route in [('adaptive',mask),('selected',selected)]:
            key=name+'_'+tag
            decisions[key]=route.tolist()
    store_result(path,dict(selection=digest(OUT/'selection.json'),manifest=digest(HOLD),
                           ids=[r['id'] for r in rows],conditions=proof,costs=costs,decisions=decisions))
    return read(path)


def evaluate():
    rows,bank=generate('holdout',False)
    routes=route_holdout(rows)
    decisions=routes['decisions']
    refs=bank['reference']
    arms={k:bank[k] for k in ARMS}
    counts={}
    for k,chosen in decisions.items():
        m=np.asarray(chosen)
        arms[k]=np.where(m[:,None],bank['challenger'],bank['unit'])
        counts[k]=int(m.sum())
    scores={k:gaussian_fid(x,refs) for k,x in arms.items()}
    comparisons={}
    for a,b in [('average_adaptive',k) for k in ('prior_adaptive','fresh_adaptive','unit','challenger')]+[
                    ('average_selected',k) for k in ('prior_selected','fresh_selected','unit','challenger')]:
        c=paired_sensitivity(arms[a],arms[b],refs,8,20261208)
        require(abs(c['full']['difference']-(scores[a]-scores[b]))<1e-7,'Inconsistent paired FID')
        comparisons[a+'_minus_'+b]=c
    store_result(OUT/'outcome.json',dict(selection=digest(OUT/'selection.json'),physical=digest(OUT/'holdout_generation.json'),
        n=len(rows),scores=scores,counts=counts,decisions=decisions,routes=digest(OUT/'holdout_routes.json'),comparisons=comparisons))
    lines=['# FLUX.1-schnell 重复生成的图像 FID 监督','',
        '在同一组 128 条训练提示上，两次独立原生生成均提供单位增益和 FF×1.0625 图像。平均监督先分别计算两套图像的单图替换 FID 差，再对两套标签等权平均。四折训练沿用同一 T5 特征和岭回归。','',
        '| 128 条新提示的实测图像配置 | FID128 | 使用高增益的条数 |','| --- | ---: | ---: |']
    for key,v in scores.items():
        n=(0 if key=='unit' else len(rows)) if key in ARMS else counts[key]
        lines.append(f'| {key} | {v:.6f} | {n} |')
    c=comparisons['average_adaptive_minus_prior_adaptive']
    lines.extend(['',f"平均监督与原监督的动态规则配对差为 {c['full']['difference']:+.6f}，"
           f"八个等大删组的近似 95% 区间为 [{c['approximate_t95'][0]:+.6f}, {c['approximate_t95'][1]:+.6f}]。",'',
           '新面板由 256 张原生四步图像组成，每条提示和种子各生成两个静态端点。冻结的规则均按提示从端点选图，本轮没有测量这些规则的动态延迟。','',
           '[留出 FID 和配对删组](outcome.json) · [两套训练标签及 OOF FID](selection.json) · [四提示重复渲染诊断](diagnostic.json)'])
    atomic_write_text(OUT/'README.md','\n'.join(lines)+'\n')


def main(stage):
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        protocol()
        if stage in ('train-images','holdout-images'):
            generate(stage.split('-')[0],True)
        elif stage=='fit':
            fit_models()
        elif stage=='evaluate':
            evaluate()


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('register','train-images','fit','holdout-images','evaluate'))
    main(cli.parse_args().stage)
