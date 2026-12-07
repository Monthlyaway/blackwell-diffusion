"""Measure the contribution of the real-feature sample count to small-query FID supervision."""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np
from scipy.linalg import eigvalsh

from benchmark_paired_objectives import BUDGETS, METHODS, SEED, split_rows
from compare_flux_supervisors import AUDIT, DATA, ROOT, read, label, load_manifest, row_hash
from paired_fid_sensitivity import _psd_eigenvalues, feature_data
from radius_fid_supervisor import HIST, components, decompose
from search_fid_features import digest, fid_terms
from search_flux_gains import save

OUT = ROOT / 'results/reports/reference_bank_fid'


class FixedRealBank:
    """Exact FID to a fixed, possibly larger real bank, over arbitrary subsets of generated rows."""
    def __init__(self, generated, real):
        x = np.asarray(generated, dtype=np.float64)
        r = np.asarray(real, dtype=np.float64)
        if min(len(x),len(r)) < 2 or x.ndim != 2 or r.ndim != 2 or x.shape[1] != r.shape[1]:
            raise ValueError("Need at least two rows and equal feature widths")
        mean = r.mean(0)
        centered_real = (r - mean) / np.sqrt(len(r)-1)
        self.real_trace = float(np.square(centered_real).sum())
        centered = x - mean
        self.gram = centered @ centered.T
        projected = centered @ centered_real.T
        self.cross_gram = projected @ projected.T

    def terms(self, ix):
        if len(ix) < 2 or len(set(ix)) != len(ix):
            raise ValueError("Require at least two distinct query rows")
        positions = np.ix_(ix,ix)
        n = len(ix)
        xx = self.gram[positions]
        mean = float(xx.mean())
        trace = (xx.trace() - n*mean) / (n-1)
        cross = self.cross_gram[positions]
        m = cross.mean(1)
        centered = (cross - m[:,None] - m[None,:] + m.mean()) / (n-1)
        values = _psd_eigenvalues(eigvalsh(centered,check_finite=False))
        # The centered query has one exact null direction for every sample count.
        cross_root = np.sqrt(values[1:]).sum()
        return dict(fid=float(mean + trace + self.real_trace - 2*cross_root),
                    mean_squared_distance=mean, generated_trace=float(trace),
                    reference_trace=self.real_trace,cross_root_trace=float(cross_root))


def checked_history(key, rows, old):
    meta = read(AUDIT/(key+'.json'))
    path = ROOT/meta['cache']
    ids, matrix, prov = feature_data(path)
    if (ids.tolist() != [r['id'] for r in rows] or digest(path) != old['cache_sha256'][key]
            or meta['sha256'] != old['cache_sha256'][key] or prov['manifest_sha256'] != old['manifest_sha256']):
        raise ValueError(f'Historical feature provenance mismatch for {key}')
    return matrix


def historical():
    old = read(HIST/'summary.json')
    manifest = DATA/'test5000.json'
    rows = load_manifest(manifest)
    if digest(manifest)!=old['manifest_sha256']:
        raise ValueError("Historical manifest changed")
    source = {k:digest(p) for k,p in {'script':Path(__file__), 'old_summary':HIST/'summary.json',
              'old_query_scores':HIST/'queries.csv'}.items()}
    with (HIST/'queries.csv').open() as f:
        small = {(r['model'],int(r['fold']),int(r['repetition']),int(r['q'])):float(r['estimate'])
                 for r in csv.DictReader(f) if r['metric']=='query_FID'}
    real = checked_history('mjhq',rows,old)
    report = {}
    for model,(cname,bname) in METHODS.items():
        c = checked_history(model+'_'+cname,rows,old)
        b = checked_history(model+'_'+bname,rows,old)
        all_trials = []
        for fold,(anchor,query,test) in enumerate(split_rows(rows)):
            roles = {k:hashlib.sha256('\n'.join(rows[i]['id'] for i in inds).encode()).hexdigest()
                     for k,inds in [('anchor',anchor),('query',query),('test',test)]}
            if roles != old['split_ids_sha256'][fold]:
                raise ValueError("Benchmark split changed")
            rho = components(fid_terms(b[anchor],real[anchor]))['rho']
            cb = FixedRealBank(c[query],real[anchor])
            bb = FixedRealBank(b[query],real[anchor])
            check = np.arange(37)
            independently = fid_terms(c[query[check]],real[anchor])
            if any(abs(val - independently[k])>1.e-8 for k,val in cb.terms(check).items()):
                raise ArithmeticError("Fixed-real covariance FID failed independent nuclear-norm check")
            target = old['models'][model]['folds'][fold]['target']['full']['difference']
            rng = np.random.default_rng(SEED+fold+100)
            for rep in range(old['repetitions']):
                sampled = rng.choice(len(query),max(BUDGETS),replace=False)
                for n in BUDGETS:
                    ix = sampled[:n]
                    raw_base, raw_c = bb.terms(ix), cb.terms(ix)
                    delta = decompose(components(raw_base),components(raw_c),rho)
                    all_trials.append(dict(fold=fold,repetition=rep,n=n,target=target,
                        matched=small[model,fold,rep,n],large_real=delta['delta_fid'],
                        large_real_radius=delta['corrected_delta'],large_real_baseline_overlap=components(raw_base)['rho']))
        summary = {}
        for n in BUDGETS:
            current = [r for r in all_trials if r['n']==n]
            target = np.asarray([r['target'] for r in current])
            methods = {}
            for k in ('matched','large_real','large_real_radius'):
                scores = np.asarray([r[k] for r in current])
                methods[k]=dict(direction_accuracy=float(np.mean(np.sign(target)==np.sign(scores))),
                                mean_absolute_error=float(np.mean(np.abs(target-scores))))
            summary[n]=methods
        report[model]=dict(summary=summary,trials=all_trials)
    save(OUT/'historical.json',dict(sources=source,cache_sha256=old['cache_sha256'],repetitions=old['repetitions'],
        models=report,scope="Historical two-fold comparison, one physical intervention per model. Fixed real bank from the 1499 "
        "independent anchor prompts; target uses generated and matched real features from the disjoint 2499 prompts. "
        "Overlapping repeated query samples are descriptive. Large-real-radius uses additional baseline anchor generations."))


def actual_flux():
    history = read(HIST/'summary.json')
    rows = load_manifest(DATA/'test5000.json')
    protocol = read(ROOT/'results/flux/prospective_supervisors_v1/protocol.json')
    indices = protocol['anchor_indices']
    if row_hash([rows[i]['id'] for i in indices]) != protocol['anchor_ids_sha256']:
        raise ValueError("Wrong reference anchor")
    real = checked_history('mjhq',rows,history)[indices]
    base = checked_history('flux_custom_svd_iter_r32',rows,history)[indices]
    rho = components(fid_terms(base,real))['rho']
    selected = read(ROOT/'results/flux/radius_supervisor_v1/selection.json')
    validation = read(ROOT/'results/flux/supervisor_comparison256/confirmation.json')
    folder=ROOT/'results/flux/direct_fid_gains_v1'
    search=load_manifest(DATA/'search.json')
    observed={}
    for record in selected['scores']:
        point=tuple(record['gains'])
        run=folder/'custom/search'/label(point)
        ids,feat,prov=feature_data(run/'features.npz')
        if (ids.tolist()!=[r['id'] for r in search] or prov['config_sha256']!=digest(run/'config.json')
                or digest(run/'features.npz')!=record['features_sha256']):
            raise ValueError("Changed FLUX native search")
        observed[point]=components(fid_terms(feat,real))
    baseline=observed[1.,1.]
    candidates=[]
    for row in selected['scores']:
        p=tuple(row['gains'])
        report=decompose(baseline,observed[p],rho)
        measured=next((v for v in validation['roles'].values() if v['control']=='custom' and v['gains']==list(p)),None)
        candidates.append(dict(gains=p,query_fid_matched=row['query_FID'],large_real_fid=observed[p]['fid'],
                large_real_delta=report['delta_fid'],large_real_radius=report['corrected_delta'],
                heldout256_fid=measured['fid'] if measured else None))
    save(OUT/'flux_first_round.json',dict(scope="Post-hoc diagnostic after 256-image results; all selectors use same 640 query images. "
        "Unmeasured held-out choices have null labels.",reference_rows=len(real),query_rows=len(search),candidates=candidates,
        source_sha256={str(p.relative_to(ROOT)):digest(p) for p in (ROOT/'results/flux/radius_supervisor_v1/selection.json',
        ROOT/'results/flux/supervisor_comparison256/confirmation.json',ROOT/'results/flux/prospective_supervisors_v1/protocol.json')},
        large_real_winner=min(candidates,key=lambda x:x['large_real_delta'])['gains'],
        large_real_radius_winner=min(candidates,key=lambda x:x['large_real_radius'])['gains']))


if __name__=='__main__':
    actual_flux()
    historical()
