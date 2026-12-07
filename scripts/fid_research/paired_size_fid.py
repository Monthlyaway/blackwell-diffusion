"""Check the first-order 1/N bias model for paired FID differences at fixed generation cost."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from benchmark_paired_objectives import BUDGETS, METHODS, QueryFID, SEED, split_rows
from compare_flux_supervisors import DATA, SEARCH, label, load_manifest, read, read_feature
from radius_fid_supervisor import HIST
from reference_bank_fid import checked_history
from sana_radius_supervisor import label as sana_label
from search_fid_features import ROOT, digest
from search_flux_gains import save

OUT = ROOT / 'results/reports/paired_size_fid'
PARTITIONS = 4


def extrapolate(full, halves, n, target):
    """If E[Delta_n] = a+b/n, the paired half panels estimate b/n."""
    return full + (1 - n/target) * (full - np.mean(halves))


def half_splits(indices, rng):
    return [pair for _ in range(PARTITIONS)
            for pair in np.split(rng.permutation(indices), 2)]


def historical():
    design = read(HIST/'summary.json')
    manifest = DATA/'test5000.json'
    rows = load_manifest(manifest)
    if digest(manifest) != design['manifest_sha256']:
        raise ValueError('Historical manifest changed')
    real = checked_history('mjhq', rows, design)
    results = {}
    for model, (candidate, control) in METHODS.items():
        c = checked_history(model+'_'+candidate, rows, design)
        b = checked_history(model+'_'+control, rows, design)
        by_size = {n: [] for n in BUDGETS}
        for fold, (anchor, query, test) in enumerate(split_rows(rows)):
            ids = {k: hashlib.sha256('\n'.join(rows[i]['id'] for i in v).encode()).hexdigest()
                   for k,v in [('anchor',anchor),('query',query),('test',test)]}
            if ids != design['split_ids_sha256'][fold]:
                raise ValueError('Row identity changed')
            estimated = QueryFID(*[np.asarray(x[query], dtype=np.float64) for x in (c,b,real)])
            target = design['models'][model]['folds'][fold]['target']['full']['difference']
            sample_rng = np.random.default_rng(SEED+fold+100)
            partition_rng = np.random.default_rng(SEED+fold+432)
            for rep in range(design['repetitions']):
                draw = sample_rng.choice(len(query), max(BUDGETS), replace=False)
                for n in BUDGETS:
                    ix = draw[:n]
                    raw = estimated(ix)
                    halves = [estimated(h) for h in half_splits(ix, partition_rng)]
                    adjusted = extrapolate(raw, halves, n, len(test))
                    by_size[n].append(dict(fold=fold,rep=rep,raw=raw,half_mean=float(np.mean(halves)),
                                           extrapolated=adjusted,target=target))
        stats = {}
        for n, values in by_size.items():
            target = np.asarray([v['target'] for v in values])
            stats[n] = {}
            for name in ('raw','extrapolated'):
                x = np.asarray([v[name] for v in values])
                stats[n][name] = dict(sign_agreement=float(np.mean(x*target>0)),
                                      mae=float(np.abs(x-target).mean()), mean_signed_error=float((x-target).mean()))
        results[model] = dict(statistics=stats, draws=by_size)
    save(OUT/'historical.json',dict(source_sha256=digest(Path(__file__)),archive_sha256=digest(HIST/'summary.json'),
         target_count=2499, partitions=PARTITIONS,repeated_subsets='Shared rows, paired comparisons; descriptive.',
         models=results))


def arm_search(model):
    parent = ROOT/'results'/model/'radius_supervisor_v1/selection.json'
    freeze = read(parent)
    if model == 'sana':
        base = ROOT/'results/sana/direct_fid_v1/search'
        ref = base/'real.npz'
        mapped = sana_label
        ref_hash = freeze['real_features_sha256']
    else:
        base = ROOT/'results/flux/direct_fid_gains_v1/custom/search'
        ref = base.parents[1]/'search/real.npz'
        mapped = label
        ref_hash = freeze['evidence']['ref_features_sha256']
    rows = load_manifest(SEARCH)
    r, _ = read_feature(ref, rows, ref_hash, {})
    pool = {}
    for arm in freeze['scores']:
        point = tuple(arm['gains'])
        feature = base/mapped(point)/'features.npz'
        matrix, _ = read_feature(feature, rows, arm['features_sha256'], {})
        pool[point] = matrix.astype(np.float64)
    baseline = pool[1.,1.]
    idx = np.arange(len(rows))
    halves = half_splits(idx, np.random.default_rng(SEED+432))
    outputs = []
    for arm in freeze['scores']:
        p = tuple(arm['gains'])
        score = QueryFID(pool[p], baseline, r.astype(np.float64))
        whole = score(idx)
        expected = arm['query_FID'] - next(x['query_FID'] for x in freeze['scores'] if x['gains']==[1.,1.])
        if abs(whole-expected) > 1.e-7:
            raise ValueError('Original paired FID128 mismatch')
        parts = [score(h) for h in halves]
        outputs.append(dict(gains=p,raw=whole,half_mean=float(np.mean(parts)),halves=parts,
                            extrapolated=extrapolate(whole,parts,len(idx),2000)))
    return dict(source_sha256=digest(parent), search_sha256=digest(SEARCH), scores=outputs,
                raw_winner=min(outputs,key=lambda v:v['raw'])['gains'],
                corrected_winner=min(outputs,key=lambda v:v['extrapolated'])['gains'],
                half_panel_winners=[min(outputs,key=lambda v:v['halves'][j])['gains'] for j in range(len(halves))])


if __name__ == '__main__':
    for m in METHODS:
        save(OUT/(m+'_five_arms.json'),arm_search(m))
    historical()
