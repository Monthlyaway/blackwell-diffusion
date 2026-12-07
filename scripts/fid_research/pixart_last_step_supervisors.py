"""Compare terminal-bias supervisors and evaluate their frozen choices on disjoint replay prompts, CPU only."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import re

import numpy as np

from atomic_metadata import atomic_write_text
from audit_last_step_screen import (ROOT, RUN, STEPS, background_blocks, jackknife, load_banks, load_panel,
                                    sampling_sensitivity, terms)
from benchmark_paired_objectives import PairedKID, ProjectedFID, QueryFID, covariance_basis, gaussian_influence
from search_fid_features import digest

METHODS = ('query_FID', 'anchored_KID_U', 'ridge_FID_influence', 'PCA64_ridge_FID')
SEED = 202612071


def score_functions(features, real_q, ab, ar, basis):
    mb, mr, pc, weight, ridge, _ = basis
    base = features[0]
    methods = {name: [lambda ix: 0.] for name in METHODS}
    for c in features[1:]:
        difference = gaussian_influence(c, base, mb, mr, weight)
        methods['query_FID'].append(QueryFID(c, base, real_q))
        methods['anchored_KID_U'].append(PairedKID(c, base, ab, ar))
        methods['ridge_FID_influence'].append(lambda ix, vector=difference: float(vector[ix].mean()))
        methods['PCA64_ridge_FID'].append(ProjectedFID(c, base, pc, ar, ridge))
    return methods


def evaluate(methods, ix):
    return {k: [f(ix) for f in lookup] for k, lookup in methods.items()}


def compare_selected(scores, test):
    empirical_best = int(np.argmin(test))
    chosen = int(np.argmin(scores))
    return dict(scores=scores, choice=chosen, heldout_fid_delta_vs_original=float(test[chosen] - test[0]),
                heldout_regret_vs_lowest=float(test[chosen] - test[empirical_best]), matches_best=chosen == empirical_best,
                pair_sign_matches={f'{a}_to_{b}': bool((scores[b]-scores[a])*(test[b]-test[a]) > 0) for a, b in STEPS})


def holdout_status(features, real, labels):
    ix = np.arange(len(real))
    full = np.array([terms(f, real) for f in features])
    reps = sampling_sensitivity(features, real, ix, labels)
    pair = {}
    for a, b in STEPS:
        center = full[b] - full[a]
        pair[f'{a}_to_{b}'] = {'delta': float(center[0]), 'jackknife': jackknife(reps[:, b] - reps[:, a], center, labels)['fid']}
    return dict(fid40=full[:, 0].tolist(), paired=pair)


def balanced_halves(labels, repeats=32):
    # C(4,2)^10 balanced labeled splits; keep each unordered split only once.
    pair = list(itertools.combinations(range(4), 2))
    sets = [np.flatnonzero(labels == c) for c in sorted(set(labels))]
    if any(len(ids) != 4 for ids in sets):
        raise ValueError('Expected four prompts per category')
    rng = np.random.default_rng(SEED)
    seen = set()
    while len(seen) < repeats:
        left = np.sort(np.concatenate([ids[list(pair[rng.integers(6)])] for ids in sets]))
        right = np.setdiff1d(np.arange(len(labels)), left)
        key = min(tuple(left), tuple(right))
        if key in seen:
            continue
        seen.add(key)
        yield left, right
        yield right, left


def rerank_crossfit(scoring, feats, real, labels):
    records = []
    for fit, test in balanced_halves(labels):
        results = evaluate(scoring, fit)
        results['retain_original'] = [0., 0., 0.]
        truth = [terms(f[test], real[test])[0] for f in feats]
        records.append(dict(choose_rows=fit.tolist(), test_rows=test.tolist(), full_fid20=truth,
                            methods={name: compare_selected(values, truth) for name, values in results.items()}))
    summary = {}
    for name in (*METHODS, 'retain_original'):
        items = [r['methods'][name] for r in records]
        contrasts = np.array([s['heldout_fid_delta_vs_original'] for s in items])
        matched = sum(s['matches_best'] for s in items)
        diff = [r['methods'][name]['heldout_fid_delta_vs_original'] - r['methods']['query_FID']['heldout_fid_delta_vs_original'] for r in records]
        summary[name] = dict(choices=dict(Counter(s['choice'] for s in items)), matched_opposite_best=matched,
                             mean_opposite_fid_delta=float(contrasts.mean()), mean_opposite_delta_vs_fid_selector=float(np.mean(diff)),
                             fewer_than_fid_selector=sum(d < 0 for d in diff), more_than_fid_selector=sum(d > 0 for d in diff),
                             same_as_fid_selector=sum(d == 0 for d in diff))
    return {'directions': len(records), 'seed': SEED, 'summary': summary, 'records': records}


def stability(results, role, method):
    matched = [v[role][method] for v in results if v['matched_block']]
    cross = [v[role][method] for v in results]
    def ranking(group):
        directions = {}
        for a, b in STEPS:
            diffs = [s[b] - s[a] for s in group]
            directions[f'{a}_to_{b}'] = dict(lower=sum(d < 0 for d in diffs), count=len(diffs),
                                              minimum=float(min(diffs)), maximum=float(max(diffs)))
        return dict(choice_counts=dict(Counter(int(np.argmin(s)) for s in group)), direction=directions)
    return dict(matched=ranking(matched), crossed=ranking(cross))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=ROOT / 'results/pixart/last_step_supervisors.json')
    args = p.parse_args()
    design, _, selected, rows, base, real = load_banks()
    at = {r['id']: i for i, r in enumerate(rows)}
    if len({' '.join(re.findall(r'\w+', r['prompt'].casefold())) for r in rows}) != len(rows):
        raise ValueError('Anchor bank contains repeated prompt text')
    ids = {role: [at[k] for k in design[role+'_ids']] for role in ('fit', 'rerank')}
    blocks = background_blocks(rows, set(design['fit_ids'] + design['rerank_ids']))
    if set(ids['fit']) & set(ids['rerank']) or set(ids['fit'] + ids['rerank']) & {ix for b in blocks for ix in b}:
        raise ValueError('Overlapping anchor and query panels')
    panels, feat_shas = {}, {}
    for role, ix in ids.items():
        panels[role], _, files = load_panel(rows, ix, selected, selected['design_sha256'], False)
        feat_shas.update(files)
    labels = np.array([rows[i]['category'] for i in ids['rerank']])
    holdout = holdout_status(panels['rerank'], real[ids['rerank']], labels)
    blocks_with_pool = list(itertools.product(range(4), repeat=2)) + [(4, 4)]
    anchors = blocks + [np.array(blocks).ravel().tolist()]
    backgrounds = []
    audit = json.loads((ROOT / 'results/pixart/last_step_screen_audit.json').read_text())
    if (audit['selection_sha256'] != digest(RUN/'selection.json') or audit['background_block_ids'] != [[rows[i]['id'] for i in b] for b in blocks]
            or any(audit['feature_files_sha256'].get(k) != v for k,v in feat_shas.items())):
        raise ValueError('Different source for the common mixed FID background comparison')
    for i, j in blocks_with_pool:
        ab, ar = base[anchors[i]], real[anchors[j]]
        basis = covariance_basis(ab, ar)
        table = dict(generated_block=i, real_block=j, matched_block=i == j, n=len(ab), ridge=basis[4], pca_variance_share=basis[5])
        for role, ix in ids.items():
            funcs = score_functions(panels[role], real[ix], ab, ar, basis)
            scores = evaluate(funcs, np.arange(len(ix)))
            direct = [terms(f, real[ix])[0] for f in panels[role]]
            np.testing.assert_allclose(scores['query_FID'], np.array(direct)-direct[0], atol=1e-7, rtol=0)
            if i != 4:
                measured = audit['results'][role]['background_delta_fid270']
                scores['mixed_FID'] = [0., measured['0_to_1'][i][j], measured['0_to_2'][i][j]]
            else:
                # Same 920 unqueried anchors for both selectors. The 40 rows of
                # the opposite query panel stay entirely outside this FID960.
                mixed = [terms(np.vstack([ab, f]), np.vstack([ar, real[ix]]))[0] for f in panels[role]]
                scores['mixed_FID'] = [float(m-mixed[0]) for m in mixed]
                if role == 'rerank':
                    half = rerank_crossfit(funcs, panels[role], real[ix], labels)
            table[role] = scores
        if i == 4:
            pooled = table
        else:
            backgrounds.append(table)
        print('Evaluated background blocks', i, j, flush=True)
    unchanged = [0., 0., 0.]
    consistency = {role: {method: stability(backgrounds, role, method) for method in pooled[role]} for role in ids}
    validation = {method: compare_selected(vals, holdout['fid40']) for method, vals in pooled['fit'].items()}
    validation['retain_original'] = compare_selected(unchanged, holdout['fid40'])
    reference = validation['query_FID']['choice']
    for v in validation.values():
        chosen = v['choice']
        effect = holdout['fid40'][chosen] - holdout['fid40'][reference]
        if chosen == reference:
            interval = [0., 0.]
        else:
            low, high = sorted((chosen, reference))
            interval = holdout['paired'][f'{low}_to_{high}']['jackknife']['t95']
            if chosen < reference:
                interval = [-interval[1], -interval[0]]
        v['heldout_vs_query_fid_choice'] = {'delta_fid40': effect, 'paired_t95': interval, 'same_checkpoint': chosen == reference}
    output = dict(source_sha256=digest(Path(__file__)), reused_supervisors_sha256=digest(Path(__file__).with_name('benchmark_paired_objectives.py')),
                  audit_sha256=digest(ROOT/'results/pixart/last_step_screen_audit.json'), selection_sha256=digest(RUN/'selection.json'),
                  feature_files_sha256=feat_shas, anchor_ids=[[rows[i]['id'] for i in block] for block in blocks], query_ids={k:[rows[i]['id'] for i in v] for k,v in ids.items()},
                  scope='Retrospective replay of three physically frozen checkpoints fitted on the 40 fit rows. Fits use candidate images only on those rows, then score the choices with unregularized paired FID2048 on all 40 disjoint rerank images and matched real features. The rerank panel was already inspected, including the mixed-bank direction reversal. No new independent outcome, selection or deployment.',
                  supervision='All scores are relative to original. Anchored KID uses a third-order polynomial kernel and diagonal-free paired query quadratic term. Full 2048-d ridge Gaussian influence and 64-d projected ridge FID use 0.5 times the mean of baseline and real feature variances as diagonal ridge. The basis and regularizer are fitted to anchor features only. FID, influence and KID have different units. Mixed FID alters 40 rows in a common bank. Full query FID compares all updated query rows to their matching real features.',
                  interpretation='Four fixed disjoint backgrounds of 230 pairs; four diagonal comparisons use matched IDs; 16 crossed cells share rows, and scores correlated through the same query. The pooled supervisor uses all 920 background pairs. Crossfit query halves are 32 unordered category-balanced splits used in both directions, preserving disjoint choices/tests within each split; the 64 contrasts are correlated. Intervals use matched stratified jackknife over rerank prompts and are conditional on selected weights and fixed native prefixes.',
                  pooled=pooled, backgrounds=backgrounds, directional_stability=consistency, actual_rerank=holdout,
                  fit_choices_and_rerank_target=validation, rerank_half_crossfit=half)
    atomic_write_text(args.out, json.dumps(output, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
