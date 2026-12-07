"""Fit the conditional expected-FID policy after the closed switch-sign diagnostic."""
import argparse
from pathlib import Path

import numpy as np

import flux_policy_rb_fit as prior
from flux_policy_rb_math import mc_expected, optimize
from flux_prompt_response import folds, predict, response
from paired_fid_sensitivity import paired_sensitivity
from verify_deployment_table import gaussian_fid

ctx, read, require, digest, ROOT = prior.ctx, prior.read, prior.require, prior.digest, prior.ROOT
OUT = ROOT/'results/flux/policy_expected_fid_exploratory_v1'


def register():
    source = prior.OUT
    paths = [Path(__file__),Path(prior.__file__),Path(optimize.__code__.co_filename),
             source/'protocol.json',source/'diagnostic.json',source/'selection.json',source/'confirmation2000.json',
             ctx.REAL, ctx.OUT/'selection.json', ctx.OUT/'portable_schnell_train.json',
             ctx.OUT/'portable_schnell_holdout.json',prior.DONOR/'train_sources.json',prior.DONOR/'holdout_sources.json',
             prior.DONOR/'selection.json',ctx.TRAIN,ctx.PANELS['schnell'],ROOT/'results/fid_protocol/verification2000.json']
    require(not read(source/'selection.json')['eligible'] and read(source/'confirmation2000.json')['scored_rows']==0,
            'Earlier diagnostic closure differs')
    p = OUT/'protocol.json'
    if not p.exists():
        require(not any((ROOT/'results/flux'/folder/'confirmation.json').exists()
                        for folder in ('extended_supervisor_holdout','prospective_supervisors_v1')), '2000 already published')
    ctx.timestamp(p,'registered_utc',dict(sources={str(f.relative_to(ROOT)):digest(f) for f in paths},
        reason='Explicit post-diagnostic empirical fit. The earlier study closed under its 8% reversal rule. '
               'Its actual switch magnitudes remained context-dependent. Optimize unconditionally on already '
               'generated images to test whether that affects hard policy performance. Both 128 and 256 have '
               'previously been examined in this research program and are development only.',
        method='Reuse unmodified registered estimator and hyperparameters. Original custom Nunchaku SVD32 '
               'unit vs FF gain 1.0625. Use actual hard image-bank FID changes in contexts independently '
               'sampled from current Bernoulli text probabilities. Conditional exact coordinate derivatives '
               'scaled by N/K for sampled coordinates, Adam from old fit-only endpoint-credit direction, '
               '6 training-normalized principal text components and intercept, fixed proximal penalty. '
               'No sign-flip prerequisite, hyperparameter search or validation-based early stopping.',
        fit='4 folds: 96 rows fit the text PCA, endpoint-credit direction and policy; 32 get hard decisions. '
            'Pool 128 out-of-fold routes for realized image FID against 2500 independent real references. '
            'Refit on all 128, freeze the last update and raw-mean T5 linear head before historical 256. '
            '128 independent common random number evaluations estimate true expected image FID for initial '
            'and fitted Bernoulli distributions on training rows; report MC SE and separate deterministic hard FIDs.',
        development='Apply the frozen all-128 hard rule (logit > 0) on historical matched 256 real JPEGs. Compare '
                    'unit, high, old T5, old CLIP, official checkpoint, with paired 8 folded prompt deletion t95 '
                    '(seed 20261206). No refit, no threshold changes. These are rowwise routes of actual PNGs.',
        confirm_gate='Register a new 2,000 comparison only if both gains are used on historical 256 and the realized '
                     'routed FID256 is strictly lower than both paired static endpoints (unit, high). Once eligible, '
                     'freeze the comparison to unit, high, old T5, CLIP and official before opening 2000 endpoint banks. '
                     'No new GPU generation. Old T5 performance is reported irrespective of the gate.',
        options=prior.OPTIONS,seed=prior.SEED))
    return digest(p)


def fit():
    proto = register()
    ids,images,x,real,bank,old = prior.training()
    n=len(ids)
    lo = np.arange(n)
    hi = lo+n
    fold=folds(ids)
    logit=np.empty(n)
    per_fold=[]
    for k in range(4):
        take=fold!=k
        head,d = optimize(bank,lo[take],hi[take],x[take],prior.SEED+1+k,**prior.OPTIONS)
        logit[~take] = response(x[~take],head)
        per_fold.append(dict(fold=k,train_indices=lo[take].tolist(),parameters=d['final'],trace=d['trace']))
        print('Finished cross-fit fold',k,flush=True)
    head,details = optimize(bank,lo,hi,x,prior.SEED+5,**prior.OPTIONS)
    expected = mc_expected(bank,lo,hi,dict(initial=np.array(details['initial_probability']),
                                           learned=np.array(details['final_probability'])),prior.SEED+6)
    w,b,info = ctx.read_weights('schnell',full=False)
    require(info==old['checkpoint'],'Changed native text projection')
    folded=ctx.fold_model(w.double().numpy(),b.double().numpy(),head)
    clip=read(prior.DONOR/'selection.json')['local']
    masks = dict(unit=np.zeros(n,bool),high=np.ones(n,bool),t5_oof=np.array(old['fit']['oof_predicted_cost'])<0,
            clip_oof=np.array(clip['oof_predicted_cost'])<0,rb_oof=logit>0,t5_full=predict(old['fit']['model'],x),
            rb_full=response(x,head)>0)
    scores=prior.mixed_scores(bank,lo,hi,masks)
    for a,m in masks.items():
        require(abs(scores[a]-gaussian_fid(np.where(m[:,None],images['challenger'],images['unit']),real))<1e-7,
                'Independent hard-route FID differs')
    require(abs(scores['t5_full']-read(prior.OUT/'diagnostic.json')['contexts']['t5']['fid'])<1e-7 and
            abs(scores['t5_oof']-old['fit']['oof_scores']['adaptive'])<1e-7, 'Different old T5 scores')
    ctx.save(OUT/'selection.json',dict(protocol=proto,ids=ids,folds=fold.tolist(),projected=head,folded=folded,
             checkpoint=info,score_against_real2500=scores,high_counts={a:int(m.sum()) for a,m in masks.items()},
             masks={a:m.tolist() for a,m in masks.items()},oof_logits=logit.tolist(),fullfit=details,fold_fits=per_fold,
             stochastic_training_fid=expected,options=prior.OPTIONS))
    print('Frozen exploratory fit',scores,expected,flush=True)


def development():
    proto=register()
    selection=read(OUT/'selection.json')
    require(selection['protocol']==proto,'Changed frozen fit')
    ids,bank,mean=prior.originals('holdout')
    require(set(ids).isdisjoint(selection['ids']), 'Development prompt overlap')
    old=read(ctx.OUT/'routes_schnell.json')
    require(old['ids']==ids and old['selection']==digest(ctx.OUT/'selection.json'),'Different old text routes')
    mask=response(mean,selection['folded'])>0
    routes=dict(rb=mask,t5=np.array(old['adaptive']),clip=np.array(old['clip_adaptive']))
    arrays={k:bank[a] for k,a in [('unit','unit'),('high','challenger'),('official','official')]}
    arrays.update({k:np.where(m[:,None],bank['challenger'],bank['unit']) for k,m in routes.items()})
    scores={k:gaussian_fid(x,bank['reference']) for k,x in arrays.items()}
    paired={k:paired_sensitivity(arrays['rb'],x,bank['reference'],groups=8,seed=20261206)
            for k,x in arrays.items() if k!='rb'}
    require(all(abs(p['full']['difference']-(scores['rb']-scores[k]))<1.e-7 for k,p in paired.items()),
            'Wrong development pair')
    eligible=bool(0<mask.sum()<len(mask) and scores['rb']<min(scores['unit'],scores['high']))
    ctx.save(OUT/'development256.json',dict(protocol=proto,selection=digest(OUT/'selection.json'),n=len(ids),
             source=digest(prior.DONOR/'holdout_sources.json'),text=digest(ctx.OUT/'portable_schnell_holdout.json'),
             ids=ids,rb_high=mask.tolist(),scores=scores,high_counts={k:int(m.sum()) for k,m in routes.items()},
             rb_vs_t5_disagreements=int((mask!=routes['t5']).sum()),paired=paired,eligible_2000=eligible))
    print('Historical development FID256',scores,'eligible2000',eligible,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('register','fit','development'))
    {'register':register,'fit':fit,'development':development}[p.parse_args().stage]()
