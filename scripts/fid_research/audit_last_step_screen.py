"""Measure fixed-prefix PixArt FID screening effects and paired prompt-sampling sensitivity on CPU."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, t
import torch

from atomic_metadata import atomic_write_text
from pixart_fid_cotangent import fid_cotangent
from search_fid_features import digest, fid_terms


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'results/pixart/last_step_replay_v2'
FIELDS = ('fid', 'mean_squared_distance', 'covariance_distance')
STEPS = ((0, 1), (1, 2), (0, 2))


def terms(x, y):
    values = fid_terms(x, y)
    return np.array([values[k] for k in FIELDS])


def weighted_terms(x, y, weights):
    """Replicate frequencies may be fractional; sample covariance has denominator sum(w)-1."""
    n = weights.sum()
    mx, my = weights @ x / n, weights @ y / n
    scale = np.sqrt(weights / (n - 1))[:, None]
    a, b = (x - mx) * scale, (y - my) * scale
    mean = np.square(mx - my).sum()
    covariance = np.vdot(a, a) + np.vdot(b, b) - 2 * np.linalg.svd(a @ b.T, compute_uv=False).sum()
    return np.array([mean + covariance, mean, covariance])


def named(values):
    return dict(zip(FIELDS, map(float, values), strict=True))


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def load_banks():
    design = json.loads((RUN / 'design.json').read_text())
    train = json.loads((RUN / 'training.json').read_text())
    selected = json.loads((RUN / 'selection.json').read_text())
    manifest = ROOT / 'results/fid_protocol/anchor1000.json'
    if (digest(manifest) != design['anchor_manifest_sha256'] or selected['training_sha256'] != digest(RUN / 'training.json')
            or selected['design_sha256'] != digest(RUN / 'design.json') or train['design_sha256'] != selected['design_sha256']):
        raise ValueError('Changed fit provenance')
    rows = json.loads(manifest.read_text())
    bank = ROOT / 'results/pixart/fid_bias_v2/anchor'
    arrays = []
    for path, key in [(bank / 'bias_+0.0000/features.npz', 'base_bank_sha256'), (bank / 'real.npz', 'real_bank_sha256')]:
        with np.load(path, allow_pickle=False) as cache:
            if digest(path) != design[key] or cache['ids'].tolist() != [r['id'] for r in rows]:
                raise ValueError('Mismatched feature bank')
            arrays.append(cache['features'].astype(np.float64))
    return design, train, selected, rows, *arrays


def load_panel(rows, panel, selected, prefix, collect_gradients):
    gradients = [[], []]
    features = [[], [], []]
    receipts = {}
    for i in panel:
        row = rows[i]
        name = row['filename'] + '.pt'
        baseline = RUN / 'capture' / (row['filename'] + '.baseline.pt')
        def load(path, **expected):
            item = torch.load(path, map_location='cpu', weights_only=True)
            if item['run'] != prefix or any(item[k] != v for k, v in expected.items()):
                raise ValueError(f'Invalid provenance in {path}')
            receipts[str(path.relative_to(RUN))] = digest(path)
            return item
        source = load(baseline, id=row['id'], exact_pipeline_PIL=True, clean_features_checked_against_PNG=True)
        capture_sha = source['capture_sha256']
        features[0].append(source['feature'].numpy())
        for arm in selected['ranked']:
            j, sha = arm['iterate'], arm['bias_sha256']
            if j:
                features[j].append(load(RUN / 'features' / sha / name, capture_sha256=capture_sha, bias_sha256=sha)['feature'].numpy())
            if collect_gradients and j < 2:
                gradients[j].append(load(RUN / 'gradients' / sha / name, capture_sha256=capture_sha, bias_sha256=sha)['gradient'].numpy())
    values = np.asarray(features, dtype=np.float64)
    if values.shape != (3, 40, 2048) or not np.isfinite(values).all():
        raise ValueError('Bad panel features')
    return values, np.asarray(gradients, dtype=np.float64), receipts


def background_blocks(rows, excluded):
    blocks = [[] for _ in range(4)]
    for label in sorted({r['category'] for r in rows}):
        pool = [i for i, r in enumerate(rows) if r['category'] == label and r['id'] not in excluded]
        pool.sort(key=lambda k: hashlib.sha256(('last-step-background-audit-v1/' + rows[k]['id']).encode()).digest())
        if len(pool) != 92:
            raise ValueError('Expected 92 unused background rows per category')
        for j, ix in enumerate(pool):
            blocks[j % 4].append(ix)
    return blocks


def background_effects(at, feats, base, real, blocks):
    # Every cell reuses identical 40 fixed prefixes, but changes which 230
    # untouched generated or real rows enter the 270-sample objective.
    reference = [np.vstack([real[at], real[block]]) for block in blocks]
    table = np.empty((3, 4, 4))
    for j, block in enumerate(blocks):
        for arm, features in enumerate(feats):
            generated = np.vstack([features, base[block]])
            for k, ref in enumerate(reference):
                table[arm, j, k] = terms(generated, ref)[0]
    return {f'{a}_to_{b}': (table[b] - table[a]).tolist() for a, b in STEPS}


def sampling_sensitivity(banks, real, at, labels):
    # Delete one matched (real, baseline, candidates) triplet at a time. Redistribute
    # its unit weight equally to the other three edited rows of the same category.
    samples = []
    for j, ix in enumerate(at):
        weights = np.ones(len(real))
        weights[at[labels == labels[j]]] = 4 / 3
        weights[ix] = 0
        samples.append([weighted_terms(b, real, weights) for b in banks])
    return np.asarray(samples)


def jackknife(replicates, center, labels):
    # Independent strata with equal stratum size (four). Satterthwaite effective
    # df retains the three-df penalty when one category dominates sampling noise.
    comp = np.array([.75 * np.square(replicates[labels == c] - replicates[labels == c].mean(axis=0)).sum(axis=0)
                     for c in sorted(set(labels))])
    variance = comp.sum(axis=0)
    df = np.square(variance) / (np.square(comp).sum(axis=0) / 3)
    se = np.sqrt(variance)
    width = t.ppf(.975, df) * se
    return {k: {'se': float(s), 'effective_df': float(f), 't95': [float(m - w), float(m + w)]}
            for k, s, f, m, w in zip(FIELDS, se, df, center, width, strict=True)}


def measure_panel(rows, at, feats, gradients, base, real, expected):
    labels = np.array([rows[i]['category'] for i in at])
    if set(Counter(labels).values()) != {4} or any(len(set(g)) != 10 for g in labels.reshape(4, 10)):
        raise ValueError('Unexpected folds')
    banks = np.tile(base, (3, 1, 1))
    banks[:, at] = feats
    full = np.array([terms(m, real) for m in banks])
    if not np.allclose(full[:, 0], expected, atol=1e-7, rtol=0):
        raise ValueError('Full-bank FID disagrees with registered results')
    scores40 = np.array([terms(f, real[at]) for f in feats])
    # Cross the generated and real bank sizes. These scores diagnose which
    # empirical distribution drives a rank change on identical replay rows.
    support_scores = {'query_gen40_real40': scores40, 'mixed_gen1000_real1000': full,
                      'query_gen40_real1000': np.array([terms(f, real) for f in feats]),
                      'mixed_gen1000_real40': np.array([terms(m, real[at]) for m in banks])}
    cotangents = []
    for arm in (0, 1):
        value, cotangent = fid_cotangent(banks[arm], real)
        np.testing.assert_allclose(value, full[arm, 0], atol=1e-7, rtol=0)
        cotangents.append(cotangent[at])
    rep = sampling_sensitivity(banks, real, at, labels)
    groups = {c: np.flatnonzero(labels == c) for c in sorted(set(labels))}
    groups.update({f'fold_{k}': np.arange(k * 10, (k + 1) * 10) for k in range(4)})
    out = {}
    for a, b in STEPS:
        delta = full[b] - full[a]
        per_group = {}
        for key, positions in groups.items():
            current = banks[a].copy()
            current[at[positions]] = feats[b, positions]
            per_group[key] = named(terms(current, real) - full[a])
        shift = feats[b] - feats[a]
        linear = float(np.vdot(cotangents[a], shift))
        # Squared mean distance and generated covariance trace are quadratic
        # in feature rows. Their combined Taylor remainder is computable
        # exactly. The other remainder arises from the cross-covariance root.
        mean_square = float(np.square(shift.sum(0) / len(base)).sum())
        quadratic = mean_square + (np.square(shift).sum() - len(base) * mean_square) / (len(base) - 1)
        cross_root_remainder = float(delta[0] - linear - quadratic)
        if cross_root_remainder > 1e-7:
            raise ValueError('Unexpected positive remainder from the negative nuclear norm')
        out[f'{a}_to_{b}'] = dict(full=named(delta), query_only_fid40_delta=named(scores40[b] - scores40[a]),
                                  crossed_bank_support={k: named(m[b] - m[a]) for k, m in support_scores.items()},
                                  feature_linear_prediction=linear, feature_exact_minus_linear=float(delta[0]-linear),
                                  generated_quadratic_remainder=float(quadratic), neg_cross_root_remainder=cross_root_remainder,
                                  feature_rms=float(np.sqrt(np.mean(shift ** 2))), group_interventions=per_group,
                                  jackknife=jackknife(rep[:, b] - rep[:, a], delta, labels),
                                  leave_one_out=[{'id': rows[i]['id'], **named(d)} for i, d in zip(at, rep[:, b]-rep[:, a], strict=True)])
    step_one, step_two = np.diff(feats, axis=0)
    alignment = {'per_prompt_feature_update_cosine_median': float(np.median([cosine(a, b) for a, b in zip(step_one, step_two, strict=True)])),
                 'category_update_effect_spearman': float(spearmanr(*[[out[k]['group_interventions'][c]['fid'] for c in sorted(set(labels))]
                                                                   for k in ('0_to_1', '1_to_2')]).statistic)}
    if gradients.size:
        alignment['aggregate_bias_gradient_cosine'] = cosine(gradients[0].sum(0), gradients[1].sum(0))
        alignment['per_prompt_bias_gradient_cosine_median'] = float(np.median([cosine(a, b) for a, b in zip(*gradients, strict=True)]))
    return dict(steps=out, alignment=alignment, captured_fid40=[named(v) for v in scores40])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=ROOT / 'results/pixart/last_step_screen_audit.json')
    args = p.parse_args()
    # A small integer-frequency sample tests both FID terms, zero weights and the covariance divisor.
    rng = np.random.default_rng(131)
    x, y = rng.normal(size=(2, 8, 11))
    w = np.array([0, 1, 3, 1, 0, 2, 1, 1])
    np.testing.assert_allclose(weighted_terms(x, y, w), terms(np.repeat(x, w, axis=0), np.repeat(y, w, axis=0)), atol=1e-11)
    design, train, selected, rows, base, real = load_banks()
    if set(design['fit_ids']) & set(design['rerank_ids']) or [s['iterate'] for s in selected['ranked']] != [0, 1, 2]:
        raise ValueError('Expected two disjoint 40-row panels and three accepted checkpoints')
    prefix = selected['design_sha256']
    row_index = {r['id']: i for i, r in enumerate(rows)}
    blocks = background_blocks(rows, set(design['fit_ids'] + design['rerank_ids']))
    results = {}
    receipts = {}
    for role in ('fit', 'rerank'):
        at = np.array([row_index[i] for i in design[role + '_ids']])
        features, gs, files = load_panel(rows, at, selected, prefix, role == 'fit')
        receipts.update(files)
        expected = [x['fid1000'] for x in selected['ranked']]
        if role == 'fit':
            expected = [train['iterations'][0]['starting_fid']] + [it['perturbations'][str(it['step'])]['fid1000'] for it in train['iterations']]
        results[role] = measure_panel(rows, at, features, gs, base, real, expected)
        results[role]['background_delta_fid270'] = background_effects(at, features, base, real, blocks)
    for i in (1, 2):
        fold = results['rerank']['steps'][f'0_to_{i}']['group_interventions']
        np.testing.assert_allclose([fold[f'fold_{j}']['fid'] for j in range(4)], selected['ranked'][i]['fold_deltas'], rtol=0, atol=1e-7)
    category = sorted({r['category'] for r in rows})
    agreement = {}
    for a, b in STEPS:
        key = f'{a}_to_{b}'
        left, right = np.array([[results[role]['steps'][key]['group_interventions'][c]['fid'] for c in category] for role in ('fit', 'rerank')])
        agreement[key] = dict(spearman=float(spearmanr(left, right).statistic), matches=int(np.sum(np.sign(left) == np.sign(right))),
                              both_negative=int(((left < 0) & (right < 0)).sum()), categories=len(category))
    report = dict(design_sha256=prefix, training_sha256=digest(RUN / 'training.json'), selection_sha256=digest(RUN / 'selection.json'),
                  background_sensitivity='Each cell uses 40 identical prompt triplets and 230 generated/230 real background rows. Matrix row selects generated block, column selects reference block. Four disjoint category-balanced background blocks use only the 920 unqueried anchor rows. Diagonal uses matching generated and real IDs; crossed cells vary background realizations independently. Cells share underlying rows and do not constitute independent validation.',
                  background_block_ids=[[rows[i]['id'] for i in block] for block in blocks],
                  scope='Existing 40 fitted and 40 reranked prompts. Each mixed bank has 960 fixed generated anchor rows. All 1000 reference features used in the objective. Query-only FID40 is a different empirical objective. No independent outcome used.',
                  jackknife='Delete one queried prompt per replicate; reweight each of the other three in its category to 4/3 on all arms and their reference. Weight of other 960 frozen anchor rows remains one. Approximate stratified delete-one jackknife and Satterthwaite t interval over prompt sensitivity, conditional on the entire feature bank and selected weights. No correction for earlier gradient/step selection, stochastic native prefixes, anchor or reference-bank uncertainty.',
                  group_interventions='Starting at earlier checkpoint for all 40 rows, apply later checkpoint only to the named category (4) or fold (10). Recompute exact FID1000. Nonlinear group effects need not sum to the full intervention.',
                  gradient='Gradients measured on the fit prompts only, for the two selected updates. Feature displacement compares the first and second increments on each fixed native prefix.',
                  results=results, category_consistency_fit_to_rerank=agreement, feature_files_sha256=receipts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(args.out, json.dumps(report, indent=2, allow_nan=False) + '\n')
    for role, panel in results.items():
        print(role, json.dumps({k: (v['full'], v['jackknife']['fid']) for k, v in panel['steps'].items()}), flush=True)


if __name__ == '__main__':
    main()
