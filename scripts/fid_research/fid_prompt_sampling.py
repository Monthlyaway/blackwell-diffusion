"""Use only available real-image features to stratify the prompts queried by an FID optimizer."""
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from benchmark_paired_objectives import METHODS, SEED, split_rows
from selector_rank_audit import DATA, EXTRA, OUT as ARCHIVE, OnQuery, load_manifest, read, source
from search_fid_features import ROOT, digest
from search_flux_gains import save

OUT = ROOT / 'results/reports/fid_prompt_sampling'
BUDGET = 128
REPEATS = 64
DEPTH = 7
PCS = 32


def partition_reference(features):
    """Recursively bisect on the largest within-node variance among the real bank's principal axes."""
    x = features.astype(np.float64)
    x -= x.mean(axis=0)
    values, vectors = eigh(x @ x.T, subset_by_index=(len(x)-PCS, len(x)-1))
    scores = vectors[:, ::-1] * np.sqrt(np.maximum(values[::-1], 0))
    groups = [np.arange(len(x))]
    for _ in range(DEPTH):
        children = []
        for group in groups:
            axis = np.argmax(scores[group].var(axis=0))
            by_coordinate = group[np.argsort(scores[group, axis], kind='stable')]
            children.extend(np.array_split(by_coordinate, 2))
        groups = children
    if sorted(np.concatenate(groups)) != list(range(len(features))):
        raise ValueError('Spatial leaves do not partition available real features')
    return groups


def draw(groups, rng, n):
    # One random systematic offset gives every ordered position inclusion probability n/N.
    # Shuffling within each leaf avoids a dependence on the final splitting coordinate.
    ordered = np.concatenate([rng.permutation(g) for g in groups])
    total = len(ordered)
    offset = rng.integers(total)
    selected = ordered[(np.arange(n) * total + offset) // n]
    if len(np.unique(selected)) != n:
        raise ValueError('A prompt was queried twice')
    return selected


def run(model):
    previous_file = ARCHIVE / (model + '_rank.json')
    previous = read(previous_file)
    rows = load_manifest(DATA / 'test5000.json')
    challenger, baseline = METHODS[model]
    arms = [baseline, challenger, *EXTRA[model][:-1]]
    features = {}
    for name in ['reference', *arms]:
        key = 'mjhq' if name == 'reference' else model + '_' + name
        features[name], fingerprint = source(key, rows)
        if fingerprint != previous['archive_sha256'][name]:
            raise ValueError('Historical feature fingerprint differs at ' + key)
    results = []
    for fold, (_, query, test) in enumerate(split_rows(rows)):
        real = features['reference'][query].astype(np.float64)
        categories = np.array([rows[i]['category'] for i in query])
        strata = {'uniform':[np.arange(len(query))],
                  'category':[np.flatnonzero(categories == c) for c in sorted(set(categories))],
                  'real_features':partition_reference(real)}
        rr = real @ real.T
        metric = {k:OnQuery(features[k][query].astype(np.float64), real, rr) for k in arms}
        targets = previous['fold_targets'][fold]
        best_fid = min(targets[k] for k in arms)
        draws = []
        if len(query) != 1000 or len(test) != 2499 or len(set(query) & set(test)) != 0:
            raise ValueError('Historical holdout differs from original partition')
        for rep in range(REPEATS):
            for policy, groups in strata.items():
                rng = np.random.default_rng([SEED, 202, fold, rep])
                subset = draw(groups, rng, BUDGET)
                scores = {k: metric[k](subset)['fid'] for k in arms}
                winner = min(arms, key=scores.get)
                draws.append(dict(rep=rep, policy=policy, winner=winner,
                                  ids=[rows[i]['id'] for i in query[subset]],
                                  scores=scores, regret=targets[winner]-best_fid,
                                  category_counts=dict(Counter(categories[subset])),
                                  real_mean_error=float(np.sum((real[subset].mean(0)-real.mean(0))**2))))
        results.append(dict(fold=fold, targets={k:targets[k] for k in arms}, query_ids_sha256=
                            hashlib.sha256('\n'.join(rows[i]['id'] for i in query).encode()).hexdigest(), draws=draws))
    summary = {}
    for policy in ('uniform','category','real_features'):
        sample = [d for f in results for d in f['draws'] if d['policy']==policy]
        summary[policy] = dict(mean_regret=float(np.mean([d['regret'] for d in sample])),
                               optimal_fraction=float(np.mean([d['regret']==0 for d in sample])),
                               mean_real_bank_mean_error=float(np.mean([d['real_mean_error'] for d in sample])),
                               winner_counts=dict(Counter(d['winner'] for d in sample)),
                               per_fold=[dict(mean_regret=float(np.mean([d['regret'] for d in f['draws'] if d['policy']==policy])),
                                          paired_fid_sd={k:float(np.std([d['scores'][k]-d['scores'][baseline]
                                          for d in f['draws'] if d['policy']==policy], ddof=1)) for k in arms[1:]})
                                          for f in results])
    save(OUT/(model+'.json'), dict(model=model, budget_per_arm=BUDGET, query_generations=BUDGET*len(arms),
         repetitions=REPEATS, real_pcs=PCS, tree_depth=DEPTH, source_sha256=digest(Path(__file__)),
         features_sha256=previous['archive_sha256'], prior_sha256=digest(previous_file),
         interpretation='Retrospective comparison of three previously measured native arms on two historical folds. '
         'Use only real features or category to allocate queries before seeing any candidate images. Same prompt IDs across arms, '
         'ordinary matched FID128 chooses the arm. Target is the opposite 2499-image standard FID. '
         'Real-feature layout needs a bank of 1000 real pictures per fold and no extra generated images. '
         'All stochastic repetitions overlap. Previous target values are known.',
         summary=summary, folds=results))
    print(model, summary, flush=True)


if __name__=='__main__':
    for name in METHODS:
        run(name)
