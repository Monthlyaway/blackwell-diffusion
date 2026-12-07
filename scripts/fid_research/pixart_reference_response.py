"""Evaluate the fixed 2500-image FID supervision on existing physical PixArt endpoints."""
from pathlib import Path

import numpy as np

from pixart_fid_context import load_training
from pixart_fid_cotangent import fid_cotangent
from pixart_large_real_fit import MATCHED, OUT, PARENT, prepare, real_bank
from pixart_last_step_fit import read
from pixart_terminal_gradient import checked_checkpoint, digest, record
from search_fid_features import fid_terms

SEED = 20261207 + 520


def cosine(a, b):
    return float(np.vdot(a,b) / (np.linalg.norm(a)*np.linalg.norm(b)))


def main():
    rows, train, _, real, real_rows = prepare()
    baseline, displacement, _, _, _ = load_training()
    bank = real_bank(real_rows)
    source = digest(PARENT/'design.json')
    value, grad = fid_cotangent(baseline, bank)
    old_value, old_grad = fid_cotangent(baseline, real[train])
    offset = .0001 * displacement.astype(np.float64)
    base = baseline.astype(np.float64)
    center = (fid_terms(base+offset, bank)['fid']-fid_terms(base-offset, bank)['fid'])/.0002
    analytic = float(np.vdot(grad, displacement))
    if abs(center-analytic)>1.e-5 or abs(value-fid_terms(baseline,bank)['fid'])>1.e-7:
        raise ArithmeticError('Large-reference FID derivative failed its actual-endpoint check')
    real_labels = np.array([r['category'] for r in real_rows])
    groups = [np.flatnonzero(real_labels == c) for c in sorted(set(real_labels))]
    rng = np.random.default_rng(SEED)
    draws = []
    for rep in range(8):
        order = np.stack([rng.permutation(g) for g in groups])
        for per_category in (40, 80, 125):
            left, right = [order[:, j*per_category:(j+1)*per_category].ravel() for j in range(2)]
            g1 = fid_cotangent(baseline, bank[left])[1]
            g2 = fid_cotangent(baseline, bank[right])[1]
            draws.append(dict(repetition=rep, real_per_bank=len(left), cosine=cosine(g1,g2),
                              left_endpoint_slope=float(np.vdot(g1, displacement)),
                              right_endpoint_slope=float(np.vdot(g2, displacement))))
    trials = {}
    for method, folder in [('ordinary', PARENT), ('shrunk', MATCHED)]:
        lock = read(folder/'fit_selection.json')
        weights = lock['training']
        curve = []
        for j, step in enumerate(weights):
            if j==0:
                features = baseline
            else:
                candidates = []
                for i in train:
                    row = rows[i]
                    path = PARENT/'capture'/(row['filename']+'.baseline.pt')
                    sig = checked_checkpoint(path,dict(id=row['id'],run=source))['capture_sha256']
                    item = checked_checkpoint(folder/'features'/step['weight']/(row['filename']+'.pt'),
                               dict(id=row['id'],run=lock['design_sha256'],weight=step['weight'],capture_sha256=sig))
                    candidates.append(item['feature'].numpy())
                features = np.stack(candidates)
            old_fid = fid_terms(features,real[train])['fid']
            if abs(old_fid-step['fid']) > 1.e-7:
                raise ValueError('Physical endpoint FID changed')
            score = fid_terms(features,bank)['fid']
            curve.append(dict(fraction=step['fraction'],weight=step['weight'],matched_delta=old_fid-old_value,
                              large_real_delta=score-value))
        trials[method] = dict(curve=curve,
            matched_winner=min(curve,key=lambda r:r['matched_delta'])['fraction'],
            large_real_winner=min(curve,key=lambda r:r['large_real_delta'])['fraction'])
    medians={str(n):float(np.median([r['cosine'] for r in draws if r['real_per_bank']==n])) for n in (400,800,1250)}
    record(OUT/'objective_response.json',dict(training_design_sha256=digest(OUT/'design.json'),
           source_sha256=digest(Path(__file__)),seed=SEED,real_bank_sha256=read_bank_hash(),repetitions=draws,
           median_cosine_by_real_count=medians,matched_vs_large_gradient_cosine=cosine(old_grad,grad),
           directional_derivative=analytic,central_finite_difference=center,training_endpoint_curves=trials,
           scope='Same 400 generated baseline images in each derivative. Real cohorts are balanced and disjoint '
                 'within draws, reused across draws. All candidate endpoints come from old fits against matched '
                 'FID400. Curves measure objective replacement at fixed physical endpoints. They do not evaluate '
                 'new weights trained on the 2500-image bank.'),immutable=True)


def read_bank_hash():
    from real_fit_reference import CACHE
    return digest(CACHE)


if __name__=='__main__':
    main()
