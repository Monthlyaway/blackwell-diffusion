"""Check physical FLUX training evidence, independently refit four folds, and audit held-out routing."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from flux_context_gain import (DONOR, OUT, REAL, ROOT, TRAIN, array_hash, dev_bank, digest, gather,
                               policy, read, read_weights, require, save, schnell_bank)
from flux_context_evaluate import certify
from flux_schnell_prompt_verify import fit_check
from paired_fid_sensitivity import paired_sensitivity
from sana_budget_fid_math import FixedReference


def training():
    selection = read(OUT/'selection.json')
    certify(selection)
    rows = read(TRAIN)
    with np.load(REAL, allow_pickle=False) as f:
        real = f['features']
    ids = [r['id'] for r in rows]
    results,units = {},{}
    for model,d in DONOR.items():
        old = read(d/'selection.json')
        if model == 'schnell':
            bank_ids,bank = schnell_bank('train',old['training_sources'],len(rows))
            old = old['local']
        else:
            bank_ids,bank = dev_bank('train',old['sources'])
        require(ids == bank_ids,'Misaligned training bank')
        proofs = read(d/'train_sources.json')['rows']
        for row,proof in zip(rows,proofs,strict=True):
            require(proof['seed'] == row['seed'] and (ROOT/proof['images']['reference']['image']).resolve() ==
                    Path(row['reference_image']).resolve(), 'Training seed or JPEG differs')
            for item in proof['images'].values():
                require(digest(ROOT/item['image']) == item['image_sha256'], 'Different physical training image')
        units[model] = bank['reference']
        w,b,source = read_weights(model,full=True)
        param = selection['models'][model]
        require(source == param['checkpoint'],'Changed projection')
        mean,h,clip,proof = gather(model,rows,w,b,source,bank['pooled_clip'],reference_forward=True)
        require(proof == param['train_conditions'],'Different native training text')
        head = param['fit']
        # This verifier uses SVD of the unsquared sample cross-factor, SVD ridge with an
        # explicit intercept and independently regenerated folds and replacement labels.
        audit = fit_check(head,ids,{**bank,'pooled_clip':h},real)
        oof_clip,oof_context = old['oof_predicted_cost'], head['oof_predicted_cost']
        labels = np.asarray(head['folds'])
        marginal = np.empty(len(ids))
        base = FixedReference(real).bind(np.concatenate((bank['unit'],bank['challenger'])))
        for fold in range(4):
            valid = np.flatnonzero(labels == fold)
            marginal[valid] = policy.replacement_costs(base,valid,valid + len(ids))[0]
        fitted = (mean @ param['folded']['weights'] + param['folded']['intercept'])
        unfolded = h @ head['model']['weights'] + head['model']['intercept']
        require(np.array_equal(fitted<0,unfolded<0) and np.allclose(fitted,unfolded,atol=1e-8,rtol=0),
                'Folded training responses mismatch')
        results[model] = dict(independent_cross_fit=audit,physical_images=sum(len(p['images']) for p in proofs),
                              fold_local_validation_cost=marginal.tolist(),
                              clip_oof_vs_fold_local_cost_spearman=float(spearmanr(oof_clip,marginal).statistic),
                              context_oof_vs_fold_local_cost_spearman=float(spearmanr(oof_context,marginal).statistic))
    require(np.array_equal(units['dev'],units['schnell']),'Models used different real reference images')
    receipt = dict(selection=digest(OUT/'selection.json'), implementation=digest(Path(__file__)),
                   independent_fit_implementation=digest(Path(__file__).with_name('flux_schnell_prompt_verify.py')),
                   real_sha256=digest(REAL),reference128_features=array_hash(units['dev']),training=results)
    save(OUT/'verify_train.json',receipt)
    print(json.dumps({m:r['independent_cross_fit'] for m,r in results.items()},indent=2))


def endpoint(model):
    outcome = read(OUT/f'outcome_{model}.json')
    routes = read(OUT/f'routes_{model}.json')
    require(outcome['routes'] == digest(OUT/f'routes_{model}.json') and
            outcome['selection'] == routes['selection'] == digest(OUT/'selection.json'),'Changed evaluation')
    signature = read(DONOR[model]/'outcome.json')['sources']
    if model == 'schnell':
        ids,bank = schnell_bank('holdout',signature,256)
    else:
        ids,bank = dev_bank('holdout',signature)
    require(ids == routes['ids'],'Changed holdout IDs')
    result = {}
    for k in ('selected','adaptive','clip_adaptive'):
        result[k] = np.where(np.asarray(routes[k])[:,None],bank['challenger'],bank['unit'])
    result.update({k:bank[k] for k in ('unit','challenger','official') if k in bank})
    errors = []
    for contrast,report in outcome['paired'].items():
        arm,control = contrast.split('_minus_')
        independent = paired_sensitivity(result[arm],result[control],bank['reference'],8,outcome['seed'])
        require(independent['omitted_indices'] == outcome['groups'], 'Different deletion groups')
        errors.extend(abs(independent['full'][k] - outcome['scores'][t]) for k,t in [('candidate',arm),('control',control)])
        for k1,k2 in [('approximate_t95','approximate_t95'),('leave_group_out_delta','deleted')]:
            errors.append(float(np.max(np.abs(np.asarray(independent[k1])-report[k2]))))
    require(max(errors)<1e-7,'Paired FID verification mismatch')
    receipt = dict(outcome=digest(OUT/f'outcome_{model}.json'), implementation=digest(Path(__file__)),
                   comparisons=len(outcome['paired']), maximum_error=max(errors))
    save(OUT/f'verify_{model}.json',receipt)
    print(json.dumps(receipt,indent=2))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('train','schnell','dev'))
    stage = cli.parse_args().stage
    if stage == 'train':
        training()
    else:
        endpoint(stage)
