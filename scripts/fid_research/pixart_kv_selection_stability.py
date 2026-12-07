"""Replay five-arm FID selection on disjoint parts of the PixArt K/V search panel."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from search_fid_features import ROOT, digest
from search_flux_gains import save
from selector_rank_audit import OnQuery

SEARCH = ROOT / 'results/pixart/masked_kv_fid_v1'
OUT = SEARCH.parent / 'masked_kv_fid200_selection_stability_v1'
BASE = 'svd32'
ARMS = [BASE, 'keys', 'values', 'keys_values', 'half_keys_values']
SIZES = [20, 50, 100]
SEED = 279034
REPETITIONS = 64


def read(path):
    return json.loads(path.read_text())


def protocol():
    manifest = SEARCH/'search200.json'
    execution = SEARCH/'search/execution.json'
    run = read(execution)
    rows = read(manifest)
    categories = Counter(r['category'] for r in rows)
    if (len(categories) != 10 or set(categories.values()) != {20}
            or len({r['id'] for r in rows}) != 200 or len({r['prompt'] for r in rows}) != 200
            or run['manifest_sha256'] != digest(manifest) or run['stage'] != 'search'
            or run['arms'] != ARMS or any(run['aliases'][a] != a for a in ARMS)
            or len(set(run['packed_weights'].values())) != len(ARMS)):
        raise ValueError('Changed search panel or physically distinct candidates')
    design = dict(search_manifest_sha256=digest(manifest), execution_sha256=digest(execution),
        script_sha256=digest(Path(__file__)), gram_source_sha256=digest(Path(__file__).with_name('selector_rank_audit.py')),
        arms=ARMS, seed=SEED, repetitions=REPETITIONS, training_counts=SIZES, heldout_count=100,
        split='Within each of 10 categories randomly permute its 20 rows and split 10/10. Use each half in each '
              'role once. Train on nested 2, 5, 10 rows per category. Score the opposite 10 per category.',
        choice='First minimum ordinary plug-in clean FID with matched real rows, common prompts and seeds.',
        agreement_guard='Secondary rule at training N=100. Keep the full-training winner only when its FID is strictly '
                        'below baseline in both disjoint balanced 50-row training halves, otherwise keep baseline.',
        endpoints='Report winner counts, agreement with opposite-100 winner, signed held-out FID improvement versus '
                  'SVD32, regret to opposite-100 optimum, rank correlation and agreement with full-panel winner.',
        scope='The training and validation rows in a split are disjoint. Repeated splits reuse all 200 search rows '
              'and realized native trajectories, so frequencies are descriptive, with no binomial confidence intervals. '
              'Do not update the registered FID200 winner or read its independent confirmation.')
    path = OUT/'design.json'
    if path.exists():
        if read(path)['design'] != design:
            raise ValueError('Frozen selection-stability design differs')
    else:
        if (SEARCH/'selection.json').exists() or any((SEARCH/'search/features').glob('*.npz')):
            raise ValueError('Register this diagnostic before search scores become available')
        save(path, dict(utc=datetime.now(timezone.utc).isoformat(), design=design,
                        search_receipts=len(list((SEARCH/'search/rows').glob('*.json')))), immutable=True)
    return rows, run


def load_grams(rows, run, selection):
    ids = [r['id'] for r in rows]
    metrics = {}
    run_sha = digest(SEARCH/'search/execution.json')
    if (selection['run'] != run_sha or selection['n'] != len(rows) or selection['aliases'] != run['aliases']
            or selection['physical_sha256'] != run['packed_weights']):
        raise ValueError('Search selection belongs to another run')
    for arm in ['reference', *ARMS]:
        path = SEARCH/'search/features'/(arm+'.npz')
        if digest(path) != selection['feature_sha256'][arm]:
            raise ValueError(f'Feature file changed for {arm}')
        with np.load(path, allow_pickle=False) as archive:
            x = archive['features']
            provenance = json.loads(str(archive['provenance']))
            if (archive['ids'].tolist() != ids or x.shape != (len(rows), 2048)
                    or x.dtype != np.float32 or not np.isfinite(x).all()
                    or provenance['source'] != arm or provenance['run'] != run_sha
                    or provenance['ordered_receipts_sha256'] != selection['ordered_receipts_sha256']):
                raise ValueError(f'Feature receipt changed for {arm}')
            x = x.astype(np.float64)
        if arm == 'reference':
            real = x
            rr = real @ real.T
        else:
            metric = OnQuery(x, real, rr)
            if abs(metric(np.arange(len(rows)))['fid'] - selection['scores'][arm]['fid']) > 1.e-7:
                raise ValueError(f'Gram FID does not reproduce the registered full-search score for {arm}')
            metrics[arm] = metric
    return metrics


def scores(metrics, ix):
    return {a:float(metrics[a](ix)['fid']) for a in ARMS}


def winner(table):
    return min(ARMS, key=table.get)


def summarize(draws, n, final, guarded=False):
    results = []
    key = 'guarded' if guarded else 'selected'
    for draw in draws:
        fit, test = draw['fit'][str(n)], draw['test100']
        selected = fit[key]
        tested_best = winner(test)
        results.append(dict(selected=selected, same=selected == tested_best, full=selected == final,
            fit_gain=fit['scores'][BASE] - fit['scores'][selected], gain=test[BASE] - test[selected],
            regret=test[selected] - test[tested_best],
            rho=float(spearmanr([fit['scores'][a] for a in ARMS], [test[a] for a in ARMS]).statistic)))
    field = lambda k: np.array([r[k] for r in results])
    gains = field('gain')
    changed = field('selected') != BASE
    return dict(training_count=n, validation_count=100, oriented_draws=len(results),
        choices=dict(Counter(field('selected'))), opposite_winner_agreement=float(field('same').mean()),
        full200_winner_agreement=float(field('full').mean()), mean_training_gain_vs_svd32=float(field('fit_gain').mean()),
        mean_opposite_gain_vs_svd32=float(gains.mean()), opposite_gain_q10_median_q90=np.quantile(gains,[.1,.5,.9]).tolist(),
        fraction_opposite_strict_gain=float((gains>0).mean()),
        fraction_opposite_strict_gain_among_updates=float((gains[changed]>0).mean()) if np.any(changed) else None,
        mean_opposite_regret=float(field('regret').mean()), mean_rank_spearman=float(field('rho').mean()))


def evaluate(rows, run):
    select_path = SEARCH/'selection.json'
    selection = read(select_path)
    if winner({k:v['fid'] for k,v in selection['scores'].items()}) != selection['winner']:
        raise ValueError('Registered search winner differs from its scores')
    metrics = load_grams(rows, run, selection)
    rng = np.random.default_rng(SEED)
    categories = sorted({r['category'] for r in rows})
    groups = [np.flatnonzero([r['category'] == cat for r in rows]) for cat in categories]
    draws = []
    for rep in range(REPETITIONS):
        ix = np.stack([rng.permutation(g) for g in groups])
        halves = [ix[:, :10], ix[:, 10:]]
        all_scores = [scores(metrics,h.ravel()) for h in halves]
        for side,h in enumerate(halves):
            fits = {}
            for n in SIZES:
                fit = all_scores[side] if n == 100 else scores(metrics,h[:, :n//10].ravel())
                fits[str(n)] = dict(scores=fit, selected=winner(fit))
            first = fits['50']['scores']
            second = scores(metrics,h[:, 5:].ravel())
            selected = fits['100']['selected']
            fits['100']['guarded'] = selected if all(s[selected] < s[BASE] for s in (first, second)) else BASE
            draws.append(dict(repeat=rep, side=side, category_ordered_training_indices=h.tolist(),
                              second_training_half50=second, fit=fits, test100=all_scores[1-side]))
    final = selection['winner']
    summaries = {str(n):summarize(draws,n,final) for n in SIZES}
    guarded = summarize(draws,100,final,guarded=True)
    result = dict(design_sha256=digest(OUT/'design.json'), search_selection_sha256=digest(select_path),
                  feature_sha256=selection['feature_sha256'], final_winner=final, categories=categories,
                  summary=summaries, agreement_guard100=guarded, draws=draws)
    save(OUT/'result.json',result,immutable=True)
    print(json.dumps(dict(full200_winner=final, summary=summaries, agreement_guard100=guarded),indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('register', 'evaluate'))
    args = parser.parse_args()
    rows, run = protocol()
    if args.stage == 'evaluate':
        evaluate(rows,run)
