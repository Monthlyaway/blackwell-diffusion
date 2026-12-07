"""Compare local Gaussian-moment supervision with measured held-out FID at fixed query cost."""
import argparse
from pathlib import Path
import hashlib

import numpy as np

from benchmark_paired_objectives import BUDGETS, METHODS, SEED, split_rows
from local_bures_kernel import LocalBuresKernel
from radius_fid_supervisor import HIST
from search_fid_features import ROOT, digest, fid_terms
from search_flux_gains import save
from selector_rank_audit import DATA, EXTRA, OUT as ORIGINAL, load_manifest, read, source


OUT = ROOT / 'results/reports/local_bures'
RANK = 64


def row_hash(rows, indices):
    return hashlib.sha256('\n'.join(rows[i]['id'] for i in indices).encode()).hexdigest()


def aggregate(draws, names):
    return {
        key: {
            'mean_heldout_regret': float(np.mean([d['regret'][key] for d in draws])),
            'best_fraction': float(np.mean([d['picks'][key] == d['best'] for d in draws])),
            'choices': {name: sum(d['picks'][key] == name for d in draws) for name in names},
        }
        for key in draws[0]['picks']
    }


def audit(model):
    rows = load_manifest(DATA / 'test5000.json')
    previous_path = ORIGINAL / (model + '_rank.json')
    previous = read(previous_path)
    history = read(HIST / 'summary.json')
    if (digest(HIST / 'summary.json') != previous['parent_summary_sha256']
            or history['manifest_sha256'] != digest(DATA / 'test5000.json')
            or digest(Path(__file__).with_name('selector_rank_audit.py')) != previous['source_sha256']):
        raise ValueError('Historical ranking inputs changed')
    challenger, baseline = METHODS[model]
    names = [baseline, challenger, *EXTRA[model][:-1]]
    reference, real_sha = source('mjhq', rows)
    if real_sha != previous['archive_sha256']['reference']:
        raise ValueError('Real image features changed')
    features = {}
    for name in names:
        features[name], sha = source(model + '_' + name, rows)
        if sha != previous['archive_sha256'][name]:
            raise ValueError(f'{name} generated features changed')
    past = {(d['fold'], d['rep'], d['n']): d['estimates'] for d in previous['draws']}
    draws = []
    for fold, (anchor, query, test) in enumerate(split_rows(rows)):
        role_hashes = {k: row_hash(rows, ix) for k, ix in zip(('anchor', 'query', 'test'), (anchor, query, test))}
        if role_hashes != history['split_ids_sha256'][fold] or (len(anchor), len(query), len(test)) != (1499, 1000, 2499):
            raise ValueError('Disjoint anchor, query and evaluation sources changed')
        ra = reference[anchor]
        ba, bq = features[baseline][anchor], features[baseline][query]
        basis = LocalBuresKernel(ra, rank=RANK)
        scorers = {k: basis.paired(features[k][query], bq, ba, ra) for k in names if k != baseline}
        targets = {k: fid_terms(features[k][test], reference[test])['fid'] for k in names}
        if any(abs(value - previous['fold_targets'][fold][k]) > 1e-6 for k, value in targets.items()):
            raise ValueError('Target FID scores differ from previous independent measurements')
        best = min(names, key=targets.get)
        rng = np.random.default_rng(SEED + fold + 100)
        for rep in range(history['repetitions']):
            order = rng.choice(len(query), max(BUDGETS), replace=False)
            for n in BUDGETS:
                ix = order[:n]
                old = past[fold, rep, n]
                if rep == 0:
                    indices = query[ix]
                    scores = {k: fid_terms(features[k][indices], reference[indices])['fid'] for k in names}
                    if any(abs(old[k]['FID'] - (s - scores[baseline])) > 1e-6 for k, s in scores.items()):
                        raise ValueError('Draws no longer match prior comparison')
                estimates = {k: (0. if k == baseline else float(scorers[k](ix))) for k in names}
                if not np.isfinite(list(estimates.values())).all():
                    raise ValueError('Invalid local objective score')
                picks = {key: min(names, key=lambda k: old[k][key]) for key in ('FID', 'KID')}
                picks.update(local_Bures=min(names, key=estimates.get), keep_SVD=baseline)
                draws.append(dict(fold=fold, rep=rep, n=n, row_sha256=row_hash(rows, query[ix]), best=best,
                                  estimates=estimates, picks=picks, regret={k: targets[v] - targets[best] for k, v in picks.items()}))
    summary = {}
    for n in BUDGETS:
        subset = [d for d in draws if d['n'] == n]
        summary[str(n)] = aggregate(subset, names)
        for key in ('FID', 'KID', 'keep_SVD'):
            if summary[str(n)][key] != previous['summary']['native'][str(n)][key]:
                # Target FIDs recomputed across BLAS implementations can differ below display precision.
                current, old = summary[str(n)][key], previous['summary']['native'][str(n)][key]
                if (current['choices'] != old['choices'] or current['best_fraction'] != old['best_fraction']
                        or abs(current['mean_heldout_regret'] - old['mean_heldout_regret']) > 1e-7):
                    raise ValueError(f'{key} does not reproduce archived selections')
    save(OUT / (model + '.json'), dict(model=model, math_sha256=digest(Path(__file__).with_name('local_bures_kernel.py')),
         audit_sha256=digest(Path(__file__)), prior_sha256=digest(previous_path), rank=RANK, summary=summary, draws=draws,
         protocol='Real-anchor leading 64 eigendirections for the covariance term; all 2048 dimensions for the mean. '
                  'Anchor generator and reference moments estimated on the same 1499 distinct historical prompts, disjoint '
                  'from each 1000-prompt query pool. Fixed three native candidates, no BF16 in ranking. Compare the selection '
                  'to standard CleanFID on 2499 opposite-fold prompts. Historical endpoints were already known. Draws overlap.',
         fold_targets=[{k: fold[k] for k in names} for fold in previous['fold_targets']]))
    print(model, summary['128'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=tuple(METHODS))
    audit(parser.parse_args().model)
