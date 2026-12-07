"""Calibrate the frozen single-run schnell policy threshold on two complete ordinary-image FIDs."""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import flux_repeat_expected_fid_fit as study
from flux_prompt_response import response
from paired_fid_sensitivity import paired_sensitivity
from sana_budget_fid_math import FixedReference
from verify_deployment_table import gaussian_fid

single,prior,repeat,ctx = study.single,study.prior,study.repeat,study.ctx
read,require,digest,ROOT = study.read,study.require,study.digest,study.ROOT
OUT = ROOT/'results/flux/hard_threshold_fid_v1'


def register():
    paths=[Path(__file__),Path(study.__file__),Path(repeat.__file__),Path(prior.__file__),Path(single.__file__),
           Path(gaussian_fid.__code__.co_filename),Path(paired_sensitivity.__code__.co_filename),
           Path(__file__).with_name('sana_budget_fid_math.py'),Path(__file__).with_name('flux_policy_rb_math.py'),
           single.OUT/'selection.json',single.OUT/'protocol.json',study.OUT/'fit.json',study.OUT/'development.json',
           repeat.OUT/'train_generation.json',repeat.OUT/'holdout_generation.json',repeat.OUT/'holdout_routes.json',
           repeat.OUT/'verification.json',prior.DONOR/'train_sources.json',prior.DONOR/'holdout_sources.json',
           ctx.OUT/'portable_schnell_train.json',ctx.OUT/'portable_schnell_holdout.json',
           ctx.TRAIN,ctx.REAL,repeat.HOLD,ctx.PANELS['schnell']]
    p=OUT/'protocol.json'
    ctx.timestamp(p,'registered_utc',dict(sources={str(x.relative_to(ROOT)):digest(x) for x in paths},
        hypothesis='The two-run expected-FID fit sometimes worsened deployed zero-threshold masks despite optimizing '
                   'its stochastic objective. Freeze the successful single-run projected-T5 head and optimize only '
                   'the strict decision threshold on its original 128 four-fold out-of-fold raw margins.',
        fit='For each attainable strict logit>threshold routing mask, use the mean of two independent complete '
            'ordinary PNG bank FIDs against the same large real2500 bank. Enumerate all distinct constant intervals '
            'including all-high, all-unit and explicitly zero. No average of feature vectors or extra model fitting. '
            'Select lowest empirical mean FID. Resolve EXACT equal values by preferring zero, then minimum absolute '
            'threshold displacement, then smaller threshold. Use the closest FP64 value to zero in each half-open '
            'interval; if the entire interval is negative, use nextafter(excluded upper bound,-infinity). Store '
            'both interval bounds; infinities are encoded as null. Leave full-model slope/scale unchanged.',
        evaluation='Freeze the fitted threshold before inference on historical 128 prompt repeat panel (primary '
                   'seed 20261208) and historical 256 (secondary 20261206). Compare actual routed image FID '
                   'with frozen zero, old T5, fixed unit and fixed high, eight common paired deletion groups for '
                   'real and generated rows. Record signed masks and interval endpoints. No changes or 2000 enrollment.',
        nesting='Four existing outer folds; within each outer 96 use each of the other three original folds as '
                'inner holdout. Refit the original one-run PCA, endpoint-credit ridge, warm start and RB coefficients '
                'using only remaining 64 run-1 images and fixed independent 2500 real images. Keep original options '
                'and use seed old_SEED+100+4*outer+inner_original_label. Calibrate on both run scores using these '
                '96 inner-heldout margins only. Apply the threshold to the original immutable one-run 96-trained '
                'outer model margins on the 32 outer validation prompts. Pool outer hard choices and compare on '
                'both original 128-image banks vs real2500. Report apparent optimism relative to globally threshold-'
                'selected OOF FID; training-size and margin-distribution differences also contribute. No hyperparameter search.',
        deployment='Rule uses unstandardized folded T5 logit > scalar threshold. Score the new hard route even '
                   'if selected threshold is zero or static. No GPU generation, new latency, or prospective panel access.'))
    return digest(p)


def data():
    ids,first,x,real,first_op,_=prior.training()
    rows,second=repeat.generate('train',False)
    one=read(single.OUT/'selection.json')
    require(ids==one['ids']==[r['id'] for r in rows] and len(ids)==128 and
            np.array_equal(np.asarray(one['oof_logits'])>0,one['masks']['rb_oof']) and
            read(repeat.OUT/'train_generation.json')['identical_original_pngs']=={'unit':0,'challenger':0},
            'Original native run, OOF logits, or repeat bank changed')
    second_op=FixedReference(real).bind(np.vstack((second['unit'],second['challenger'])))
    return ids,x,[first,second],real,[first_op,second_op],one


def intervals(logits):
    x=np.asarray(logits,dtype=np.float64)
    require(x.ndim==1 and len(x)>0 and np.isfinite(x).all(),'Need finite hard decision margins')
    u=np.unique(x).tolist()
    for lo,hi in zip([None,*u],[*u,None],strict=True):
        if (lo is None or lo<=0) and (hi is None or hi>0):
            t=0.
        elif hi is not None and hi<=0:
            t=float(np.nextafter(hi,-np.inf))
        else:
            t=float(lo)
        require(np.isfinite(t),'No finite FP64 threshold realizes the all-high region on this margin range')
        yield dict(lower=lo,upper=hi,lower_inclusive=lo is not None,upper_inclusive=False,threshold=t)


def cut(logits,lo,hi,banks):
    x=np.asarray(logits,dtype=np.float64)
    lo,hi=np.asarray(lo),np.asarray(hi)
    require(x.shape==lo.shape==hi.shape and len(banks)==2,'Expected two paired endpoint banks')
    curve=[]
    for region in intervals(x):
        t=region['threshold']
        mask=x>t
        idx=np.where(mask,hi,lo)
        scores=[bank.fid(idx) for bank in banks]
        require(np.isfinite(scores).all(),'Nonfinite actual image FID')
        curve.append(dict(**region,scores=scores,average=float(np.mean(scores)),high=int(mask.sum())))
    selected=min(curve,key=lambda r:(r['average'],r['threshold']!=0,abs(r['threshold']),r['threshold']))
    return dict(threshold=selected['threshold'],interval={k:selected[k] for k in ('lower','upper','lower_inclusive','upper_inclusive')},
                scores=selected['scores'],average=selected['average'],curve=curve)


def physical_scores(images,mask,real):
    return [gaussian_fid(np.where(mask[:,None],x['challenger'],x['unit']),real) for x in images]


def scale_table(margin):
    return dict(mean=float(margin.mean()),std=float(margin.std()),quantiles=np.quantile(margin,[0,.1,.25,.5,.75,.9,1]).tolist())


def fit():
    proto=register()
    ids,x,images,real,ops,one=data()
    logit=np.asarray(one['oof_logits'])
    full=response(x,one['projected'])
    idx=np.arange(len(ids))
    picks=cut(logit,idx,idx+len(idx),ops)
    threshold=picks['threshold']
    mask=logit>threshold
    zero=logit>0
    used=[g['threshold'] for g in picks['curve']]
    require(0. in used and len(used)==len(np.unique(logit))+1 and picks['curve'][0]['high']==len(ids) and
            picks['curve'][-1]['high']==0,'Incomplete attainable route grid')
    # Direct unsquared reference SVD checks on optimum, zero and both constant masks.
    for t in {threshold,0.,used[0],used[-1]}:
        scores=next(g['scores'] for g in picks['curve'] if g['threshold']==t)
        require(np.allclose(scores,physical_scores(images,logit>t,real),rtol=0,atol=1e-7),'Independent two-image FID mismatch')
    baseline=physical_scores(images,zero,real)
    previous=read(study.OUT/'fit.json')['realized_fid']
    require(np.allclose(baseline,[previous[k]['one_oof'] for k in ('first','second')],rtol=0,atol=1e-7),
            'Zero threshold changed the original two runs')
    fullmask=full>threshold
    fold=np.array(one['folds'])
    bias=dict(oof=scale_table(logit),full=scale_table(full),fold_oof={str(i):scale_table(logit[fold==i]) for i in range(4)},
              median_full_minus_oof=float(np.median(full-logit)),spearman=float(spearmanr(logit,full).statistic),
              full_high=int(fullmask.sum()),oof_high=int(mask.sum()),mask_disagreements=int((fullmask!=mask).sum()))
    ctx.save(OUT/'selection.json',dict(protocol=proto,source=digest(single.OUT/'selection.json'),ids=ids,
             threshold=threshold,region=picks['interval'],curve=picks['curve'],oof_logits=logit.tolist(),oof_mask=mask.tolist(),
             oof_signed=np.where(mask,1,-1).tolist(),change_vs_zero=(mask.astype(int)-zero.astype(int)).tolist(),
             oof_scores=picks['scores'],oof_mean=picks['average'],zero_oof_scores=baseline,full_scores=physical_scores(images,fullmask,real),
             full_zero_scores=physical_scores(images,full>0,real),scale=bias,updated_folded_intercept=one['folded']['intercept']-threshold))
    print('Frozen OOF threshold, exact region, per-run FIDs, zero',threshold,picks['interval'],picks['scores'],baseline,flush=True)


def measure(ids,bank,text,old,selection,one,seed):
    margin=response(text,one['folded'])
    t=selection['threshold']
    masks=dict(threshold=margin>t,zero=margin>0,t5=np.asarray(old,bool),unit=np.zeros(len(ids),bool),high=np.ones(len(ids),bool))
    shifted=dict(one['folded'],intercept=selection['updated_folded_intercept'])
    require(np.array_equal(response(text,shifted)>0,masks['threshold']),'Folding the one scalar into intercept changed deployed routes')
    arrays={k:np.where(m[:,None],bank['challenger'],bank['unit']) for k,m in masks.items()}
    real=bank['reference']
    scores={k:gaussian_fid(a,real) for k,a in arrays.items()}
    pairs={k:paired_sensitivity(arrays['threshold'],a,real,groups=8,seed=seed) for k,a in arrays.items() if k!='threshold'}
    require(all(abs(q['full']['difference']-(scores['threshold']-scores[k]))<1e-7 for k,q in pairs.items()),'Wrong paired contrast')
    return dict(ids=ids,n=len(ids),scores=scores,paired=pairs,high_counts={k:int(m.sum()) for k,m in masks.items()},
                signed_masks={k:np.where(m,1,-1).tolist() for k,m in masks.items()},logit=margin.tolist(),
                signed_change_vs_zero=(masks['threshold'].astype(int)-masks['zero'].astype(int)).tolist(),
                changed_vs_zero=int((masks['threshold']!=masks['zero']).sum()))


def develop():
    proto=register()
    s=read(OUT/'selection.json')
    one=read(single.OUT/'selection.json')
    require(s['protocol']==proto and s['source']==digest(single.OUT/'selection.json'),'Different frozen rule')
    rr,bank=repeat.generate('holdout',False)
    w,b,source=ctx.read_weights('schnell',False)
    require(source==one['checkpoint'],'Changed conditioning checkpoint')
    text,x,_,proof=ctx.gather('schnell',rr,w,b,source)
    origin=read(repeat.OUT/'holdout_routes.json')
    ids=[r['id'] for r in rr]
    require(ids==origin['ids'] and proof==origin['conditions'] and
            np.allclose(response(text,one['folded']),response(x,one['projected']),rtol=0,atol=1e-8),'Different primary text inputs')
    first=measure(ids,bank,text,origin['decisions']['prior_adaptive'],s,one,20261208)
    ids,bank,text=prior.originals('holdout')
    old=read(ctx.OUT/'routes_schnell.json')
    require(ids==old['ids'] and set(ids).isdisjoint(first['ids']) and set(ids+first['ids']).isdisjoint(s['ids']),
            'Different or overlapping prompt rows')
    second=measure(ids,bank,text,old['adaptive'],s,one,20261206)
    prev=read(study.OUT/'development.json')
    for d,ref in [(first,prev['primary128']),(second,prev['secondary256'])]:
        require(d['ids']==ref['ids'] and all(abs(d['scores'][a]-ref['scores'][b])<1e-7 for a,b in
                    [('zero','one'),('t5','t5'),('unit','unit'),('high','high')]),'Changed historical held-out comparators')
    ctx.save(OUT/'development.json',dict(protocol=proto,selection=digest(OUT/'selection.json'),threshold=s['threshold'],
             region=s['region'],primary128=first,secondary256=second,new_generation_calls=0,latency=None))
    print('Historical primary128',first['scores'],'secondary256',second['scores'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('register','fit','development'))
    {'register':register,'fit':fit,'development':develop}[p.parse_args().stage]()
