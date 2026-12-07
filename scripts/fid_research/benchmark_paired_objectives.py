"""Cross-fit terminal distribution objectives on the previously observed MJHQ5000 panel.

CPU only. Candidate features enter scoring exclusively through the query rows. Each
fold's FID target is evaluated on the opposite half. The anchors contain only
baseline and reference features. Negative differences always favor the candidate.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, eigvalsh, svdvals

from atomic_metadata import atomic_write_text
from paired_fid_sensitivity import feature_data, paired_difference, paired_sensitivity
from search_fid_features import ROOT, digest, fid_terms


SEED = 20261207
BUDGETS = (64, 128, 256)
METHODS = {"sana": ("i3_output_mse", "svd_iter_r32"),
           "flux": ("custom_i3_output_mse", "custom_svd_iter_r32")}


def split_rows(rows):
    kept, seen = [], set()
    for i, row in enumerate(rows):
        key = ' '.join(re.findall(r'\w+', row['prompt'].casefold()))
        if key not in seen:
            kept.append(i)
            seen.add(key)
    halves = np.array_split(np.random.default_rng(SEED).permutation(kept), 2)
    folds = []
    for h in range(2):
        anchor, query = halves[h][1000:], halves[h][:1000]
        test = halves[1-h]
        if set(anchor) & set(query) or set(anchor) & set(test) or set(query) & set(test):
            raise RuntimeError('Overlapping roles in split')
        folds.append((anchor, query, test))
    return folds


class QueryFID:
    """Exact paired query FID via precomputed inner products for repeated subsets."""
    def __init__(self, c, b, r):
        self.real = r @ r.T
        self.pairs = [(a @ a.T, a @ r.T) for a in (c, b)]

    def __call__(self, ix):
        sel, n = np.ix_(ix, ix), len(ix)
        rr = self.real[sel]
        scores = []
        for aa, ar in self.pairs:
            xx, xr = aa[sel], ar[sel]
            centroid = xx.mean() + rr.mean() - 2 * xr.mean()
            trace = (xx.trace() + rr.trace() - n * (xx.mean() + rr.mean())) / (n - 1)
            cross = xr - xr.mean(axis=0) - xr.mean(axis=1, keepdims=True) + xr.mean()
            scores.append(centroid + trace - 2 * svdvals(cross, check_finite=False).sum() / (n-1))
        return float(scores[0] - scores[1])


def covariance_basis(b, r):
    """Top 64 pooled within-source PCs, plus full regularized Gaussian transport."""
    mu_b, mu_r = b.mean(0), r.mean(0)
    cb, cr = np.cov(b, rowvar=False), np.cov(r, rowvar=False)
    mean_var = (cb.trace() + cr.trace()) / (2 * cb.shape[0])
    ridge = .5 * mean_var
    pooled = (cb + cr) * .5
    largest, pc = eigh(pooled, subset_by_index=[len(cb) - 64, len(cb) - 1], check_finite=False)
    for cov in (cb, cr):
        cov.flat[::len(cov)+1] += ridge
    e, v = eigh(cb, check_finite=False)
    root = (v * np.sqrt(e)) @ v.T
    inv = (v / np.sqrt(e)) @ v.T
    cross = root @ cr @ root
    e, v = eigh((cross + cross.T)*.5, check_finite=False)
    transport = inv @ ((v * np.sqrt(e)) @ v.T) @ inv
    return mu_b, mu_r, pc, np.eye(len(cb)) - transport, ridge, float(largest.sum()/pooled.trace())


def gaussian_influence(c, b, mu_b, mu_r, weight):
    # Difference of quadratic influence functions evaluated at two paired points.
    return 2 * (c-b) @ (mu_b - mu_r) + ((c-b) @ weight * (c+b-2*mu_b)).sum(1)


def kernel(x, y):
    """Clean-FID polynomial KID kernel on unstandardized Inception features."""
    return (1 + (x @ y.T) / x.shape[1]) ** 3


class PairedKID:
    def __init__(self, c, b, anchor_b, anchor_r):
        def witness(x):
            return kernel(x, anchor_b).mean(1) - kernel(x, anchor_r).mean(1)
        self.linear = 2 * (witness(c) - witness(b))
        cb = kernel(c, b)
        self.squared = kernel(c, c) + kernel(b, b) - cb - cb.T

    def __call__(self, ix):
        gram = self.squared[np.ix_(ix, ix)]
        # Exclude the paired diagonal. Query is independent of both anchor means.
        quadratic = (gram.sum() - gram.trace()) / (len(ix) * (len(ix)-1))
        return float(self.linear[ix].mean() + quadratic)


class ProjectedFID:
    def __init__(self, c, b, pca, anchor_r, ridge):
        self.c, self.b = c @ pca, b @ pca
        r = anchor_r @ pca
        self.mu = r.mean(0)
        self.reg = ridge * np.eye(r.shape[1])
        rc = np.cov(r, rowvar=False) + self.reg
        e, v = eigh(rc, check_finite=False)
        self.root = (v * np.sqrt(e)) @ v.T

    def __call__(self, ix):
        def score(a):
            offset = a.mean(0) - self.mu
            cov = np.cov(a, rowvar=False) + self.reg
            cross = self.root @ cov @ self.root
            e = eigvalsh((cross + cross.T)*.5, check_finite=False)
            return offset @ offset + cov.trace() - 2*np.sqrt(np.maximum(e, 0)).sum()
        return float(score(self.c[ix]) - score(self.b[ix]))


def run_fold(c, b, r, indices, model, fold, repeats):
    anchor, q, test = indices
    # Never use candidate outputs to construct the anchor or fit the basis.
    ab, ar, cq, bq, rq = (np.asarray(x[ix], dtype=np.float64) for x,ix in
                            ((b,anchor), (r,anchor), (c,q), (b,q), (r,q)))
    mu_b, mu_r, pc, weight, ridge, variance_share = covariance_basis(ab, ar)
    influence = gaussian_influence(cq, bq, mu_b, mu_r, weight)
    exact = QueryFID(cq, bq, rq)
    projected = ProjectedFID(cq, bq, pc, ar, ridge)
    kid = PairedKID(cq, bq, ab, ar)
    sanity = np.arange(17)
    direct = fid_terms(cq[sanity], rq[sanity])['fid'] - fid_terms(bq[sanity], rq[sanity])['fid']
    if not np.isclose(exact(sanity), direct, atol=1e-8):
        raise ArithmeticError('Gram-space FID failed direct check')
    if len(test) % 7:
        raise ValueError('This fixed historical split expects 7 equal uncertainty groups')
    target = paired_sensitivity(c[test], b[test], r[test], groups=7, seed=SEED+fold)
    target.pop('omitted_indices')
    delta = target['full']['difference']
    results = []
    rng = np.random.default_rng(SEED + fold + 100)
    for rep in range(repeats):
        query = rng.choice(len(q), max(BUDGETS), replace=False)
        for budget in BUDGETS:
            ix = query[:budget]
            for name, val in [('query_FID', exact(ix)), ('PCA64_ridge_FID', projected(ix)),
                              ('ridge_FID_influence', float(influence[ix].mean())),
                              ('anchored_KID_U', kid(ix))]:
                results.append(dict(model=model, fold=fold, repetition=rep, q=budget, metric=name,
                                    estimate=val, test_delta_fid=delta, same_sign=bool(val*delta > 0)))
    return results, dict(target=target, anchor=len(anchor), query_pool=len(q), ridge=ridge,
                         pca64_anchor_variance_fraction=variance_share,
                         query_fid_sanity_abs_error=abs(exact(sanity)-direct))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repeats', type=int, default=64)
    p.add_argument('--output', type=Path, default=ROOT/'results/reports/paired_objectives_historical5000')
    args = p.parse_args()
    if args.repeats < 2:
        p.error('At least two query draws required')
    args.output.mkdir(parents=True, exist_ok=True)
    inputs = ROOT/'results/reports/historical5000_fid_sensitivity'
    manifest = ROOT/'artifacts/data/test5000.json'
    rows = json.loads(manifest.read_text())
    ids = [v['id'] for v in rows]
    hashes = {}
    def load(label):
        record = json.loads((inputs/(label+'.json')).read_text())
        path = ROOT/record['cache']
        sha = digest(path)
        data_ids, f, prov = feature_data(path)
        if sha != record['sha256'] or data_ids.tolist()!=ids or prov['manifest_sha256'] != digest(manifest):
            raise ValueError(f'Historical cache mismatch at {label}')
        hashes[label] = sha
        return f
    r = load('mjhq')
    folds = split_rows(rows)
    fold_sha = lambda ix: hashlib.sha256('\n'.join(ids[i] for i in ix).encode()).hexdigest()
    report = dict(seed=SEED, repetitions=args.repeats, manifest_sha256=digest(manifest),
                  source_sha256=digest(Path(__file__)), cache_sha256=hashes,
                  split_ids_sha256=[dict(zip(('anchor','query','test'),map(fold_sha,v))) for v in folds],
                  models={})
    all_results = []
    for model, (cname, bname) in METHODS.items():
        c, b = load(model+'_'+cname), load(model+'_'+bname)
        entries = []
        for fold, indices in enumerate(folds):
            results, info = run_fold(c, b, r, indices, model, fold, args.repeats)
            all_results.extend(results)
            entries.append(info)
            print(model, fold, info['target']['full'], flush=True)
        report['models'][model] = {'folds': entries, 'budgets': {}}
        for q in BUDGETS:
            metrics = {}
            for method in ('query_FID','PCA64_ridge_FID','ridge_FID_influence','anchored_KID_U'):
                rr = [a for a in all_results if a['model']==model and a['q']==q and a['metric']==method]
                per_fold = []
                for fold in range(len(folds)):
                    ff = [a for a in rr if a['fold']==fold]
                    low, mid, high = np.quantile([a['estimate'] for a in ff], [.05,.5,.95])
                    per_fold.append(dict(same_sign=float(np.mean([a['same_sign'] for a in ff])),
                                         selection_rate=float(np.mean([a['estimate'] < 0 for a in ff])),
                                         p05=low, median=mid, p95=high))
                metrics[method] = dict(mean_same_sign=float(np.mean([a['same_sign'] for a in rr])),folds=per_fold)
            # Always retaining baseline is a decision baseline and has no estimated candidate difference.
            metrics['always_retain_SVD'] = dict(mean_correct_decision=float(np.mean([a['target']['full']['difference'] >= 0 for a in entries])))
            report['models'][model]['budgets'][q] = metrics
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(all_results[0])); writer.writeheader(); writer.writerows(all_results)
    atomic_write_text(args.output/'queries.csv', stream.getvalue())
    atomic_write_text(args.output/'summary.json', json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
