"""Cross the FID200 selections with both rank-down backends on one held-out image panel."""
from collections import Counter

import numpy as np
from scipy.stats import t

import pixart_kv_fid_search as kv
from pixart_rank32_atomic_lattice import require

BACKENDS = ('release', 'hybrid')


def factorial(release_winner, hybrid_winner):
    winners = dict(baseline=kv.BASE, release_selected=release_winner, hybrid_selected=hybrid_winner)
    require(all(v in kv.POINTS for v in winners.values()), 'Unknown FID200 winner')
    roles, physical = {}, {}
    for backend in BACKENDS:
        roles[backend] = {}
        for name, candidate in winners.items():
            label = backend + '--' + candidate
            roles[backend][name] = label
            physical[label] = [backend, candidate]
    return roles, physical


def contrast_definitions(roles):
    release, hybrid = (roles[a] for a in BACKENDS)
    def pair(a,b):
        return [(a,1), (b,-1)]
    definitions = {'primary_deployed': pair(hybrid['hybrid_selected'], release['baseline'])}
    for backend in BACKENDS:
        r = roles[backend]
        definitions[backend+'_hybrid_selection_minus_release_selection'] = pair(r['hybrid_selected'], r['release_selected'])
        for name in ('release_selected', 'hybrid_selected'):
            definitions[backend+'_'+name+'_minus_baseline'] = pair(r[name], r['baseline'])
    for name in release:
        definitions['hybrid_minus_release_'+name] = pair(hybrid[name], release[name])
    definitions['selection_by_backend_interaction'] = (
        pair(hybrid['hybrid_selected'], hybrid['release_selected'])
        + pair(release['release_selected'], release['hybrid_selected']))
    return definitions


def summarize(samples):
    samples = np.asarray(samples, dtype=np.float64)
    require(samples.shape == (11,) and np.isfinite(samples).all(), 'Expected full FID and ten paired deletions')
    center, dropped = float(samples[0]), samples[1:]
    se = float(np.sqrt(.9 * np.square(dropped-dropped.mean()).sum()))
    width = float(t.ppf(.975,9)) * se
    return dict(estimate=center, leave_group_out=dropped.tolist(), delete_group_se=se, approximate_t95=[center-width,center+width])


def contrasts(samples, roles):
    result = {}
    for name, terms in contrast_definitions(roles).items():
        coeff = Counter()
        for label, sign in terms:
            coeff[label] += sign
        active = {label:c for label,c in coeff.items() if c}
        total = np.zeros(11, dtype=np.float64)
        for label, c in active.items():
            total += c*np.asarray(samples[label])
        result[name] = dict(coefficients=active, **summarize(total))
    return result


def heldout(banks, roles, labels):
    labels = np.asarray(labels)
    real = banks['reference']
    require(len(labels) == len(real) and set(labels.tolist()) == set(range(10)), 'Expected ten deletion groups')
    samples = {}
    for label, bank in banks.items():
        if label == 'reference':
            continue
        full = kv.fid_terms(bank,real)['fid']
        dropped = [kv.fid_terms(bank[labels!=g], real[labels!=g])['fid'] for g in range(10)]
        samples[label] = np.array([full, *dropped])
    return dict(absolute={a:summarize(s) for a,s in samples.items()}, contrasts=contrasts(samples, roles))
