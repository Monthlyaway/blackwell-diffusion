"""Hold the policy parameterization fixed and integrate two observed native runs in its FID updates."""
import argparse
from pathlib import Path

import numpy as np

import flux_policy_rb_explore as single
import flux_policy_rb_fit as prior
import flux_schnell_repeat_fid as repeat
from flux_repeat_expected_fid_math import TwoRunFID, fit_two_runs
from flux_policy_rb_math import mc_expected, routed
from flux_prompt_response import folds, response
from sana_budget_fid_math import FixedReference
from verify_deployment_table import gaussian_fid

ctx, read, digest, require = prior.ctx, prior.read, prior.digest, prior.require
ROOT = prior.ROOT
OUT = ROOT/'results/flux/repeat_expected_fid_v1'


def register():
    sources = [Path(__file__), Path(fit_two_runs.__code__.co_filename), Path(mc_expected.__code__.co_filename),
               Path(prior.__file__), Path(repeat.__file__), Path(ctx.__file__), ctx.TRAIN, ctx.REAL, repeat.HOLD,
               ctx.PANELS['schnell'], ctx.OUT/'portable_schnell_train.json', prior.DONOR/'train_sources.json',
               prior.DONOR/'holdout_sources.json', single.OUT/'protocol.json', single.OUT/'selection.json',
               single.OUT/'development256.json', repeat.OUT/'protocol.json', repeat.OUT/'train_generation.json',
               repeat.OUT/'holdout_generation.json', repeat.OUT/'holdout_routes.json',
               repeat.OUT/'verification.json', ROOT/'results/flux/repeat_signal_fid_v1/verification.json']
    registry = OUT/'protocol.json'
    ctx.timestamp(registry, 'registered_utc', dict(sources={str(p.relative_to(ROOT)):digest(p) for p in sources},
        signal='Two ordinary runs at identical prompts and gains give only 0.170 Spearman correlation of FID '
               'replacement labels. Older offline fits averaged surrogate labels. Check consistency when both '
               'ordinary FIDs directly supply every stochastic policy-gradient step.',
        fit='With the old one-run image bank, construct the same six PCA components, extra ridge direction, '
            'initial weights and L2 center per fold. Reuse its folds, seeds, Adam settings, and number of '
            'steps. For each sampled route/coordinate, compute the hard-image FID difference in each of '
            'the two complete ordinary native runs, and average the differences with equal weights. '
            'No synthetic feature averages. 128 training prompts, same 2500 real references.',
        measurement='Report individual and average true hard image FIDs on training prompts, four-fold '
                    'out-of-fold masks, and Monte Carlo estimates of stochastic true FID at both initial '
                    'and final policies. Freeze the final full-training head without tuning. Primary '
                    'development contrast: two-run minus one-run policy on the separate previously used '
                    'repeat holdout128 PNGs and its 128 matched real JPEGs. Secondary same contrast '
                    'on historical 256 images and 256 real JPEGs. Report both static controls and the old '
                    'T5 rule on each, eight paired delete groups per panel (seeds 20261208 and 20261206). '
                    'Neither panel is a previously unseen final test. Do not search the development masks, '
                    'interpolate heads, or replace the already frozen prospective one-run rule.',
        options=prior.OPTIONS, seed=prior.SEED))
    return digest(registry)


def fit():
    protocol = register()
    ids, first, text, real, first_bank, old_t5 = prior.training()
    rows, second = repeat.generate('train',False)
    require(ids == [r['id'] for r in rows], 'Different repeat order')
    require(read(repeat.OUT/'train_generation.json')['identical_original_pngs'] == {'unit':0,'challenger':0},
            'A duplicate endpoint image was introduced')
    second_bank = FixedReference(real).bind(np.vstack((second['unit'],second['challenger'])))
    bank = TwoRunFID(first_bank, second_bank)
    previous = read(single.OUT/'selection.json')
    index = np.arange(len(ids))
    fold = folds(ids)
    require(previous['ids'] == ids and previous['folds'] == fold.tolist(), 'Different one-run fit population')
    oof = np.empty(len(ids))
    per_fold = []
    for part in range(4):
        train = fold != part
        head, info = fit_two_runs(bank,index[train],index[train]+len(ids),text[train],prior.SEED+part+1,**prior.OPTIONS)
        oof[~train] = response(text[~train],head)
        per_fold.append(dict(fold=part,training=index[train].tolist(),parameters=info['final'],trace=info['trace']))
    head, details = fit_two_runs(bank,index,index+len(ids),text,prior.SEED+5,**prior.OPTIONS)
    require(np.allclose(details['initial'],previous['fullfit']['initial'],rtol=0,atol=1e-11),
            'One-run and two-run fits must have identical initial parameters')
    w,b,source = ctx.read_weights('schnell',full=False)
    require(source == previous['checkpoint'] == old_t5['checkpoint'],'Native text projection changed')
    folded = ctx.fold_model(w.double().numpy(),b.double().numpy(),head)
    full_logits = response(text,head)
    masks = dict(unit=index < 0, high=index >= 0, one_oof=np.array(previous['masks']['rb_oof']),
                 two_oof=oof > 0, one_full=np.array(previous['masks']['rb_full']), two_full=full_logits > 0)
    scores = {}
    for tag,images,physical in [('first',first,first_bank),('second',second,second_bank)]:
        scores[tag] = {key:routed(physical,index,index+len(ids),mask) for key,mask in masks.items()}
        for key,mask in masks.items():
            features = np.where(mask[:,None],images['challenger'],images['unit'])
            require(abs(gaussian_fid(features,real)-scores[tag][key])<1e-7,'Routed FID differs from factor SVD')
    require(abs(scores['first']['one_oof']-previous['score_against_real2500']['rb_oof'])<1e-7,
            'Original one-run OOF score changed')
    probability = {k:np.array(details[k+'_probability']) for k in ('initial','final')}
    probs = dict(initial=probability['initial'],learned=probability['final'])
    expected = {tag:mc_expected(op,index,index+len(ids),probs,prior.SEED+6)
                for tag,op in [('first',first_bank),('second',second_bank),('both',bank)]}
    ctx.save(OUT/'fit.json',dict(protocol=protocol,ids=ids,checkpoint=source,projected=head,folded=folded,
             folds=fold.tolist(),fold_fits=per_fold,fullfit=details,stochastic_fid=expected,
             realized_fid=scores, masks={k:m.tolist() for k,m in masks.items()},n=len(ids),real_n=len(real)))
    print('Two-rendering objective OOF and full-fit actual FID',scores,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('register','fit'))
    if parser.parse_args().stage=='fit':
        fit()
    else:
        register()
