"""Attribute the change in empirical image FID along random paths of native gain replacements."""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from atomic_metadata import atomic_write_text
import flux_context_gain as context
import flux_prompt_response as linear
from flux_schnell_prompt_verify import bank as schnell_bank
from sana_budget_fid_math import FixedReference
from verify_deployment_table import gaussian_fid
from verify_flux_prompt_gain import digest, open_bank, read, require

ROOT = context.ROOT
OUT = ROOT / 'results/reports/flux_permutation_gain_fid_v1'
MODELS = ('dev', 'schnell')
PAIRS = 16
SEED = 2026120805


def design():
    files = [Path(__file__).resolve(), Path(linear.__file__), Path(context.__file__),
             Path(__file__).with_name('sana_budget_fid_math.py'), context.REAL, context.OUT/'selection.json',
             context.OUT/'schnell_train_projected.npz', context.OUT/'portable_schnell_train.json',
             context.OUT/'schnell_holdout_mean.npz', context.OUT/'portable_schnell_holdout.json',
             context.TRAIN, *context.PANELS.values()]
    for folder in context.DONOR.values():
        files.extend(folder/name for name in ('selection.json', 'train_sources.json', 'train_features.npz'))
    path = OUT/'protocol.json'
    if not path.exists():
        require(not (context.DEV_START).exists() and not (context.DONOR['dev']/'outcome.json').exists(),
                'Register before the independent dev cohort')
    spec = dict(sources={str(f.relative_to(ROOT)):digest(f) for f in files},
                reason='The signed cost from two endpoint contexts had weak out-of-fold rank agreement despite '
                       'a change in aggregate routed image FID. Estimate each image replacement in mixed contexts.',
                budget=dict(antithetic_permutation_pairs=PAIRS, seed=SEED, endpoints=[1,1.0625],
                            search_prompts=128, reference_images=2500),
                estimator='Mean signed change along uniform random permutations and their reversals, multiplied '
                          'by the number of rows. Each path telescopes to the high-minus-unit FID.',
                fitting='Keep the original splits, ridge strength, zero threshold and OOF whole-bank FID '
                        'selection. Recompute permutation labels on only the 96 training rows of each fold. '
                        'Use dev pooled CLIP and schnell projected T5 as in the respective earlier selected '
                        'predictors. The endpoint-symmetrized control uses precisely the same embeddings.',
                tests='Per-prompt changes in sign and ranking, additivity of labels, half-sample Monte Carlo '
                      'agreement, OOF FID, routing agreement. External comparisons use fresh dev128 '
                      'and previously examined schnell256 matched JPEG panels. No new GPU deployment '
                      'or use of the registered schnell2000 and common5000 evaluation to fit this model.')
    context.timestamp(path, 'registered_utc', spec)
    return path


def path_costs(bank, unit, high, pairs=PAIRS, seed=SEED):
    unit, high = np.asarray(unit), np.asarray(high)
    n = len(unit)
    if n < 2 or high.shape != unit.shape or unit.shape != (n,) or pairs < 2:
        raise ValueError('Expected two equally sized banks and at least two random paired paths')
    rng = np.random.default_rng(seed)
    start, end = bank.fid(unit), bank.fid(high)
    draws = np.empty((pairs,n))
    for k in range(pairs):
        order = rng.permutation(n)
        both = np.zeros(n)
        for path in (order,order[::-1]):
            selected, previous = unit.copy(), start
            for idx in path:
                selected[idx] = high[idx]
                score = bank.fid(selected)
                both[idx] += score - previous
                previous = score
            require(abs(previous-end)<1.e-9, 'Different all-high endpoint')
        draws[k] = both*(n/2)
    require(np.allclose(draws.mean(axis=1), end-start, rtol=0, atol=1e-9), 'Path did not telescope')
    return draws


def text_matrix(model, split, ids, features):
    if model == 'dev':
        return features['pooled_clip']
    field = 'projected' if split=='train' else 'mean'
    path = context.OUT/f'schnell_{split}_{field}.npz'
    require(digest(path)==read(context.OUT/f'portable_schnell_{split}.json')['matrix_sha256'],
            'Different T5 features')
    with np.load(path,allow_pickle=False) as f:
        require(ids==f['ids'].tolist(),'Unpaired T5 rows')
        return f[field]


def input_bank(model, split):
    folder = context.DONOR[model]
    if split=='train':
        fit = read(folder/'selection.json')
        signature = fit['sources'] if model=='dev' else fit['training_sources']
    else:
        signature = read(folder/'outcome.json')['sources']
    if model=='dev':
        return open_bank(split,signature)
    return schnell_bank(split,signature,128 if split=='train' else 256)


def measure(model, real):
    ids, features = input_bank(model,'train')
    x = text_matrix(model,'train',ids,features)
    n = len(ids)
    rows, fold = np.arange(n), linear.folds(ids)
    bank = FixedReference(real).bind(np.vstack((features['unit'],features['challenger'])))
    old = (read(context.DONOR[model]/'selection.json') if model=='dev'
           else read(context.OUT/'selection.json')['models'][model]['fit'])
    require(old['folds']==fold.tolist(), 'Different training folds')
    predicted = np.empty(n)
    for k in range(4):
        train,valid = rows[fold!=k], rows[fold==k]
        labels = path_costs(bank,train,train+n,seed=SEED+k+1).mean(axis=0)
        predicted[valid] = linear.response(x[valid],linear.fit_linear(x[train],labels))
    high = predicted<0
    chosen = np.where(high,rows+n,rows)
    scores = {a:bank.fid(indices) for a,indices in [('unit',rows),('challenger',rows+n),('adaptive',chosen)]}
    for k in ('unit','challenger'):
        require(abs(scores[k]-old['oof_scores'][k])<1.e-7, 'Different static endpoint FID')
    selected_images = np.where(high[:,None],features['challenger'],features['unit'])
    require(abs(gaussian_fid(selected_images,real)-scores['adaptive'])<1e-7, 'Independent OOF FID differs')
    draws = path_costs(bank,rows,rows+n)
    label = draws.mean(axis=0)
    prior = np.asarray(old['symmetrized_cost'])
    static_change = scores['challenger']-scores['unit']
    half_a,half_b = np.split(draws,2)
    diagnostics = dict(endpoint_difference=static_change, old_mean_cost=float(prior.mean()),
                       permutation_mean_cost=float(label.mean()), sign_changes=int(np.sum((label<0)!=(prior<0))),
                       cost_rank_corr=float(spearmanr(label,prior).statistic),
                       half_sample_rank_corr=float(spearmanr(half_a.mean(0),half_b.mean(0)).statistic),
                       mean_abs_change=float(np.mean(abs(label-prior))),
                       monte_carlo_median_se=float(np.median(draws.std(0,ddof=1)/np.sqrt(PAIRS))),
                       endpoint_oof_scores=old['oof_scores'],endpoint_winner=old['winner'],
                       oof_route_changes=int(np.sum(high!=(np.asarray(old['oof_predicted_cost'])<0))))
    head = linear.fit_linear(x,label)
    if model=='schnell':
        w,b,_ = context.read_weights(model,full=False)
        deployed = context.fold_model(w.double().numpy(),b.double().numpy(),head)
    else:
        deployed = head
    return dict(ids=ids,folds=fold.tolist(),pair_contributions=draws.tolist(),
                endpoint_labels=prior.tolist(),diagnostics=diagnostics,scores=scores,
                winner=min(scores,key=scores.get),oof_predict=predicted.tolist(),high_count=int(high.sum()),
                deployed=deployed)


def train():
    protocol = design()
    with np.load(context.REAL,allow_pickle=False) as f:
        real = f['features']
    models = {m:measure(m,real) for m in MODELS}
    context.save(OUT/'selection.json', dict(protocol=digest(protocol), models=models))


def evaluate(model):
    from flux_context_evaluate import paired_panels
    selection = read(OUT/'selection.json')
    require(selection['protocol']==digest(design()),'Changed study')
    candidate = selection['models'][model]
    ids, bank = input_bank(model,'holdout')
    rows = read(context.PANELS[model])
    require(ids==[r['id'] for r in rows] and set(ids).isdisjoint(candidate['ids']),'Wrong holdout')
    x = text_matrix(model,'holdout',ids,bank)
    costs = linear.response(x,candidate['deployed'])
    high = costs<0
    selected = (high if candidate['winner']=='adaptive'
                else np.full(len(x),candidate['winner']=='challenger',dtype=bool))
    if model=='schnell':
        old = np.asarray(read(context.OUT/'routes_schnell.json')['adaptive'])
    else:
        old = linear.predict(read(context.DONOR['dev']/'selection.json')['model'],x)
    arms = {a:bank[a] for a in ('unit','challenger','official') if a in bank}
    for name,mask in [('adaptive',high),('selected',selected),('endpoint_rule',old)]:
        arms[name] = np.where(mask[:,None],bank['challenger'],bank['unit'])
    stats = paired_panels(arms,bank['reference'],20261206 if model=='schnell' else 20261208)
    result = dict(selection=digest(OUT/'selection.json'), donor=digest(context.DONOR[model]/'holdout_sources.json'),
                  ids=ids, cost=costs.tolist(), high=high.tolist(), selected=selected.tolist(),
                  winner=candidate['winner'], selected_high=int(selected.sum()),
                  adaptive_route_changes=int(np.sum(high!=old)), statistics=stats)
    context.save(OUT/(model+'_holdout.json'),result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('register','train','schnell','dev'))
    stage = parser.parse_args().stage
    if stage=='register':
        design()
    elif stage=='train':
        train()
    else:
        evaluate(stage)
