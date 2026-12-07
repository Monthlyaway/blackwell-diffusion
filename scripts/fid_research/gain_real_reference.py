"""Test whether changing only the real samples changes FID's choice among native gain settings."""
from collections import Counter
from pathlib import Path

import numpy as np

from compare_flux_supervisors import BASE, POINTS, SEARCH, read
from flux_feature_response import read_inputs
from paired_fid_sensitivity import _psd_eigenvalues
from pixart_large_real_fit import real_bank
from real_fit_reference import CACHE, OUT as REAL
import sana_radius_supervisor as sana
from search_fid_features import ROOT, digest, fid_terms
from search_gains import record

OUT = ROOT/'results/reports/gain_real_reference'
SEED = 20261207 + 733


class Score:
    """Exact sample FID for fixed generated features against subsets of an indexed real bank."""
    def __init__(self, generated, real):
        x = generated.astype(np.float64)
        self.mean = x.mean(0)
        self.real = np.asarray(real, dtype=np.float64)
        centered = (x-self.mean)/np.sqrt(len(x)-1)
        self.trace = float(np.square(centered).sum())
        self.cross = centered @ self.real.T
        self.real_squares = np.einsum('ij,ij->i',self.real,self.real)

    def __call__(self, indices):
        x = self.cross[:,indices]
        x = x-x.mean(1,keepdims=True)
        # Centered generated features have one exact sample-space null direction.
        values = _psd_eigenvalues(np.linalg.eigvalsh((x@x.T)/(len(indices)-1)))[1:]
        mean = self.real[indices].mean(0)
        trace = (self.real_squares[indices].sum()-len(indices)*(mean@mean))/(len(indices)-1)
        return float(np.square(self.mean-mean).sum()+trace+self.trace-2*np.sqrt(values).sum())


def inputs(model):
    if model=='flux':
        features, real, terms, _, signatures = read_inputs()
        return {k:features[k] for k in POINTS}, real, {k:terms[k]['fid'] for k in POINTS}, signatures
    rows = sana.load_manifest(SEARCH)
    real, signature = sana.real_features('search',rows,read(sana.SOURCE/'source.json')['feature_policy'])
    features, terms, sources = {}, {}, {'reference':signature}
    for key, locked in zip(sana.POINTS,read(sana.SOURCE/'selection.json')['realized_search'], strict=True):
        f, item, score = sana.candidate_features(sana.SOURCE,'search',rows,key,real)
        if score != locked:
            raise ValueError('SANA gain query changed')
        features[key], terms[key], sources[str(key)] = f, item['fid'], score['features_sha256']
    return features, real, terms, sources


def measure(model, target, categories):
    features, paired_real, original, sources = inputs(model)
    scores = {k:Score(f,target) for k,f in features.items()}
    points = list(scores)
    if points[0]!=BASE or len(points)!=5 or len(paired_real)!=128:
        raise ValueError('Incorrect first-round native controls')
    full = np.arange(len(target))
    all_scores = {k:score(full) for k, score in scores.items()}
    for k,f in features.items():
        if (abs(all_scores[k]-fid_terms(f,target)['fid'])>1.e-6 or
                abs(original[k]-fid_terms(f,paired_real)['fid'])>1.e-7):
            raise ValueError('FID failed full-reference cross-check')
    groups = [np.flatnonzero(categories==c) for c in sorted(set(categories))]
    rng = np.random.default_rng(SEED)
    draws = []
    for repetition in range(24):
        order = np.stack([rng.permutation(g) for g in groups])
        # Interleave categories in random order. Each R128 contains 12 or 13 per category.
        order = order[rng.permutation(len(groups))]
        for n in (128,400,1250):
            ordered = order.T.ravel()
            sides = []
            for side in range(2):
                ix = ordered[side*n:(side+1)*n]
                losses = [s(ix) for s in scores.values()]
                sides.append(dict(pick=points[int(np.argmin(losses))],delta=[v-losses[0] for v in losses]))
            draws.append(dict(repetition=repetition,n=n,sides=sides))
    summaries = {}
    for n in (128,400,1250):
        chosen = [r['sides'] for r in draws if r['n']==n]
        summary = {str(k):v for k,v in Counter(item['pick'] for pair in chosen for item in pair).items()}
        summaries[str(n)] = dict(counts=summary, paired_winner_agreement=float(np.mean([a['pick']==b['pick'] for a,b in chosen])))
    return dict(points=points, matched_reference_winner=min(original,key=original.get),
                fresh_reference_winner=min(all_scores,key=all_scores.get),
                full_reference_delta=[all_scores[k]-all_scores[BASE] for k in points],
                matched_delta=[original[k]-original[BASE] for k in points], draws=draws, summary=summaries,
                source_sha256=sources)


if __name__=='__main__':
    rows = read(REAL/'manifest.json')
    bank = real_bank(rows)
    categories = np.array([r['category'] for r in rows])
    output = {model:measure(model,bank,categories) for model in ('flux','sana')}
    # JSON-normalize point tuples so repeated immutable writes compare identical JSON values.
    import json
    record(OUT/'selectors.json', json.loads(json.dumps(dict(results=output,source_sha256=digest(Path(__file__)),
        training_real_sha256=digest(CACHE), seed=SEED,scope='Retrospective analysis. The same 128 generated '
        'images per arm are reused throughout. Resampling changes only the MJHQ training references; preserves '
        'balanced categories in each half. Two halves are disjoint within each draw but reused across draws. '
        'Native candidates, generation seed and RAM/GPU costs are fixed; no held-out score enters the selector.'))), immutable=True)
