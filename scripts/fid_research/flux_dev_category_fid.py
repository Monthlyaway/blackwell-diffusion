"""Freeze two FID choices on the original native dev images and test them on fresh prompts."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import flux_dev_pooled_fid as pooled
from pixart_poll_winner import store_result
from search_fid_features import digest, fid_terms
from search_flux_gains import save


OUT = pooled.OUT.parent / 'category_fid_v1'
ARMS = (pooled.UNIT, pooled.CHALLENGER)
read = pooled.read


def category_weights(labels, target_counts):
    counts = Counter(labels)
    if (set(counts) != set(target_counts) or min(counts.values()) < 2
            or min(target_counts.values()) < 1):
        raise ValueError('Each target category needs at least two observed feature rows')
    total = sum(target_counts.values())
    return np.array([target_counts[c] / (total * counts[c]) for c in labels], dtype=np.float64)


def weighted_fid(generated, real, weights):
    """Apply probability weights to generated rows; keep the authentic reference uniform."""
    x, y = np.asarray(generated, dtype=np.float64), np.asarray(real, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if (x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1] or min(len(x), len(y)) < 2
            or w.shape != (len(x),) or not np.isfinite(w).all() or np.min(w) <= 0
            or not np.isclose(w.sum(), 1, rtol=0, atol=1.e-12)
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError('Invalid feature matrices or probability weights')
    mx, my = w @ x, y.mean(axis=0)
    a = np.sqrt(w / (1 - w @ w))[:, None] * (x - mx)
    b = (y - my) / np.sqrt(len(y) - 1)
    mean = float(np.square(mx - my).sum())
    covariance = float(np.square(a).sum() + np.square(b).sum()
                       - 2 * np.linalg.svd(a @ b.T, compute_uv=False).sum())
    return dict(fid=mean + covariance, mean_squared_distance=mean, covariance_distance=covariance)


def score_pair(banks, real, rows, target_counts):
    weights = category_weights([r['category'] for r in rows], target_counts)
    score = {policy:{} for policy in ('empirical', 'category_weighted')}
    for arm in ARMS:
        x = banks[arm]
        score['empirical'][arm] = fid_terms(x, real)
        score['category_weighted'][arm] = weighted_fid(x, real, weights)
    winners = {policy:min(ARMS, key=lambda a:terms[a]['fid']) for policy,terms in score.items()}
    deltas = {policy:terms[pooled.CHALLENGER]['fid'] - terms[pooled.UNIT]['fid']
              for policy,terms in score.items()}
    return dict(
        scores=score, delta_challenger_minus_unit=deltas, winner=winners,
        effective_generated_count=float(1 / (weights @ weights)),
        category_counts=dict(Counter(r['category'] for r in rows)))


def register():
    root = pooled.panel.ROOT
    target = pooled.panel.PANELS/'real_fit2500/manifest.json'
    final = pooled.panel.PANELS/'final5000.json'
    initial = Path(read(pooled.SOURCE/'design.json')['search']['path'])
    files = [target, final, initial, pooled.OUT/'new_fit128.json', pooled.OUT/'challenger.json',
             pooled.OUT/'protocol.json', pooled.OUT/'implementation.json', Path(__file__).resolve()]
    counts = Counter(r['category'] for r in read(target))
    final_counts = Counter(r['category'] for r in read(final))
    if len(counts) != 10 or set(counts.values()) != {250} or final_counts != {k:500 for k in counts}:
        raise ValueError('The final prompt target and real training bank must have the same class proportions')
    plan = dict(source={str(p.resolve().relative_to(root)):digest(p) for p in files},
                target_counts=dict(counts), arms=list(ARMS), generated_n=128, reference_n=2500,
                target='Match the generated category mass to the known ten-class proportions of final5000. '
                       'Each observed generated row in class c gets probability 0.1/n_c. '
                       'Use weighted sample covariance with divisor 1-sum(w^2); real features stay uniform. '
                       'This is one pooled Gaussian, not the macro-average of ten classwise FIDs.',
                selection='Among official and the existing large-reference challenger, freeze the lower '
                          'training objective for each policy. Ties retain official. No new training renders.',
                test='On the already-queued additional 128, independently rendered at BOTH checkpoints, '
                     'score each frozen choice by ordinary unweighted FID against all real2500, then '
                     'as a secondary measure against the 128 matched new reference images. '
                     'The primary shares its fixed real target with training. These 128 are held out '
                     'only for the frozen first-batch estimators, and are training for the parent pooled method.',
                chronology='The original nine scores and the large-reference challenger were known. '
                           'No category-weighted score or second-batch generated feature was used to design the comparison.')
    path = OUT/'protocol.json'
    if path.exists():
        if read(path)['plan'] != plan:
            raise ValueError('Category comparison inputs changed')
    else:
        if (pooled.OUT/'extra128/execution.json').exists() or (OUT/'choice.json').exists():
            raise ValueError('Freeze protocol before second-batch generation or category-weighted scores')
        save(path, dict(plan=plan, registered_utc=datetime.now(timezone.utc).isoformat()), immutable=True)
    return plan, read(initial)


def choose():
    plan, rows = register()
    screen, banks, real = pooled.screening.screen()
    points = {pooled.UNIT:list(pooled.BASE), pooled.CHALLENGER:screen['challenger']}
    selected = {a:banks[tuple(p)] for a,p in points.items()}
    summary = score_pair(selected, real, rows, plan['target_counts'])
    for arm, point in points.items():
        expected = next(v['fid128_real2500'] for v in screen['points'] if v['gains'] == point)
        if abs(summary['scores']['empirical'][arm]['fid'] - expected) > 1.e-7:
            raise ValueError('Empirical FID disagrees with the frozen physical screen')
    target = OUT/'choice.json'
    if not target.exists() and (pooled.OUT/'extra128/execution.json').exists():
        raise ValueError('Too late to freeze prospective first-batch choices')
    timestamp = read(target)['frozen_utc'] if target.exists() else datetime.now(timezone.utc).isoformat()
    store_result(target, dict(protocol=digest(OUT/'protocol.json'), screen=digest(pooled.OUT/'challenger.json'),
                              points=points, n=len(rows), real_n=len(real), new_images=0,
                              frozen_utc=timestamp, **summary))
    return read(target), real


def evaluate():
    if not (OUT/'choice.json').is_file() or not (pooled.OUT/'selection.json').is_file():
        raise ValueError('Both first-batch choices and second-batch native images are required')
    chosen, real = choose()
    rows = read(pooled.OUT/'new_fit128.json')
    folder = pooled.OUT/'extra128'
    native = read(pooled.OUT/'selection.json')
    study = read(pooled.SOURCE/'design.json')
    run = digest(folder/'execution.json')
    banks, receipt = pooled.images.measure(folder, rows, list(ARMS), run, study['feature_policy'])
    if (receipt['feature_sha256'] != native['new_bank']['feature_sha256'] or native['run'] != run
            or native['points'] != chosen['points'] or native['manifest'] != digest(pooled.OUT/'new_fit128.json')):
        raise ValueError('Second-batch generator settings or image features differ')
    outcomes = {}
    for ref_name, ref in [('independent_real2500', real), ('matched_real128', banks['reference'])]:
        fids = {arm:fid_terms(banks[arm], ref)['fid'] for arm in ARMS}
        winner = min(ARMS, key=fids.get)
        outcomes[ref_name] = dict(fid=fids, best=winner,
            selected_fid={p:fids[a] for p,a in chosen['winner'].items()},
            regret={p:fids[a] - fids[winner] for p,a in chosen['winner'].items()})
    if any(abs(outcomes['independent_real2500']['fid'][a] - native['scores'][a]['second']) > 1.e-7 for a in ARMS):
        raise ValueError('Second-batch ordinary FID did not reproduce the pooled receipt')
    result = dict(choice=digest(OUT/'choice.json'), pooled_selection=digest(pooled.OUT/'selection.json'),
                  feature_sha256=receipt['feature_sha256'], outcomes=outcomes, n=len(rows), new_images=0)
    store_result(OUT/'outcome.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['choose', 'evaluate'])
    stage = parser.parse_args().stage
    if stage == 'choose':
        print(choose()[0]['delta_challenger_minus_unit'])
    else:
        print(evaluate()['outcomes'])
