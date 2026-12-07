"""Verify physical inputs and separate category and prompt contributions to the repeated response."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

import flux_schnell_repeated_signal as study
from flux_schnell_repeated_signal import ARMS, OUT, ROOT, digest, read, require, store_result


def conditioned_response(u, v, groups):
    """Average distinct-prompt cross product within each category, weighting categories by their row counts."""
    u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
    groups = np.asarray(groups)
    require(u.ndim == 2 and u.shape == v.shape and groups.shape == (len(u),), 'Wrong paired rows')
    require(np.isfinite(u).all() and np.isfinite(v).all(), 'Nonfinite feature change')
    result = []
    for g in np.unique(groups):
        a, b = u[groups == g], v[groups == g]
        n = len(a)
        require(n > 1, 'Distinct-prompt control needs at least two prompts per category')
        matched = np.vdot(a,b)
        other = (a.sum(0) @ b.sum(0)-matched)/(n*(n-1))
        result.append((n, other))
    return float(sum(n*x for n,x in result)/len(u))


def sources():
    rows = read(ROOT/'artifacts/data/search.json')
    old = read(study.OLD/'train_sources.json')
    fresh = read(study.REPEATS/'train_generation.json')
    prior, repeat = {}, {}
    image_hashes = set()
    ids = [r['id'] for r in rows]
    folder = study.REPEATS/'train128'
    output = read(OUT/'result.json')
    require(output['implementation'] == digest(Path(study.__file__)) and output['rows'] == digest(OUT/'rows.npz')
            and all(digest(ROOT/path) == sha for path, sha in output['inputs'].items()), 'Changed base diagnosis')
    require(fresh['run']==digest(folder/'execution.json') and read(folder/'execution.json')['manifest']
            ==digest(ROOT/'artifacts/data/search.json'),'Different fresh generation')
    signed_rows = [read(folder/'rows'/(r['filename']+'.json')) for r in rows]
    with np.load(study.OLD/'train_features.npz', allow_pickle=False) as bank:
        require(bank['ids'].tolist() == ids and len(ids)==len(set(ids))==128, 'Wrong original row order')
        for arm in ARMS:
            path = folder/'features'/(arm+'.npz')
            require(digest(path)==fresh['feature_sha256'][arm], 'Unbound new feature archive')
            with np.load(path, allow_pickle=False) as f:
                require(f['ids'].tolist()==ids and f['features'].shape==bank[arm].shape==(128,2048), 'Wrong repeat archive')
                meta = json.loads(str(f['provenance']))
                require(meta['run']==fresh['run'] and meta['ordered_receipts_sha256']==fresh['ordered_receipts_sha256']
                        and meta['mode']=='clean' and meta['device']=='cuda' and not meta['tf32'], 'Unmatched CUDA features')
                image_hashes.update(meta['image_hashes'])
                for i, (r, previous, rendered) in enumerate(zip(rows,old['rows'],signed_rows,strict=True)):
                    src=previous['images'][arm]
                    image_hashes.add(src['image_sha256'])
                    new=folder/'images'/arm/(r['filename']+'.png')
                    require(previous['id']==rendered['id']==r['id'] and previous['seed']==rendered['seed']==r['seed']
                            and hashlib.sha256(bank[arm][i].tobytes()).hexdigest()==src['feature_sha256']
                            and digest(ROOT/src['image'])==src['image_sha256'] and rendered['run']==fresh['run']
                            and rendered['images'][arm]==meta['image_hashes'][i]==digest(new)
                            and meta['image_hashes'][i]!=src['image_sha256'], 'Changed paired images '+r['id'])
                prior[arm] = bank[arm].astype(float)
                repeat[arm] = f['features'].astype(float)
    require(len(image_hashes)==4*len(rows), 'Duplicated physical PNG across studied runs or arms')
    return rows, prior, repeat, output


def endpoint_mean_check(unit, high, target, i):
    """Symmetrized finite replacement in squared mean distances, scaled by the panel size."""
    def term(x):
        return np.square(x.mean(0)-target).sum()
    fwd, rev = unit.copy(), high.copy()
    fwd[i], rev[i] = high[i], unit[i]
    return float((term(fwd)-term(unit) + term(high)-term(rev))*len(unit)/2)


def verify():
    rows, first, second, original = sources()
    labels = ['endpoint','anchored']
    with np.load(OUT/'rows.npz', allow_pickle=False) as f:
        g = np.array([r['category'] for r in rows])
        require(f['category'].tolist()==g.tolist() and f['ids'].tolist()==[r['id'] for r in rows], 'Wrong paired archive')
        u,v=(bank['challenger']-bank['unit'] for bank in (first,second))
        nu, nv = np.linalg.norm(u,axis=1), np.linalg.norm(v,axis=1)
        same=np.sum(u*v,axis=1)
        energy=(nu*nu+nv*nv)/2
        np.testing.assert_allclose(f['cross'],same,rtol=1e-12)
        np.testing.assert_allclose(f['total'],energy,rtol=1e-12)
        np.testing.assert_allclose(f['unit_repeat'],np.linalg.norm(first['unit']-second['unit'],axis=1))
        np.testing.assert_allclose(f['high_repeat'],np.linalg.norm(first['challenger']-second['challenger'],axis=1))
        within=conditioned_response(u,v,g)
        with np.load(ROOT/'results/fid_protocol/real_fit2500/features.npz',allow_pickle=False) as ref:
            real=ref['features'].astype(float)
            target=real.mean(0)
            require(real.shape==(2500,2048), 'Wrong fixed real population')
        with np.load(study.ANCHOR/'background.npz',allow_pickle=False) as bg:
            require(bg['features'].shape==(4000,2048),'Wrong generated population')
            bg_mean=bg['features'].astype(float).mean(0)
        residual, checks, errors = {}, {}, {}
        for name in labels:
            a,b=(f[key+'_'+name] for key in ('prior','fresh'))
            ac,bc=a.copy(),b.copy()
            for category in np.unique(g):
                ix=g==category
                ac[ix]-=ac[ix].mean()
                bc[ix]-=bc[ix].mean()
            residual[name]=study.reliability(ac,bc)
            checks[name]=study.reliability(a,b)
            require(checks[name]==original['label_reliability'][name], 'Different reliability')
        for key,bank in [('prior',first),('fresh',second)]:
            unit,high=bank['unit'],bank['challenger']
            expected=4001*(np.square((4000*bg_mean+high)/4001-target).sum(1)
                          -np.square((4000*bg_mean+unit)/4001-target).sum(1))
            errors[key+'_anchored_mean']=float(np.max(np.abs(expected-f[key+'_anchored_mean'])))
            expected=np.array([endpoint_mean_check(unit,high,target,i) for i in range(len(rows))])
            errors[key+'_endpoint_mean']=float(np.max(np.abs(expected-f[key+'_endpoint_mean'])))
            for label in labels:
                np.testing.assert_allclose(f[key+'_'+label+'_mean']+f[key+'_'+label+'_cov'], f[key+'_'+label],atol=1e-12)
        require(max(errors.values())<1e-8, 'Explicit FID mean-term finite replacement disagrees')
    near=np.sqrt(np.finfo(float).eps)*max(nu.max(),nv.max())
    result=dict(result=digest(OUT/'result.json'),implementation=digest(Path(__file__)),fresh_banks={
        a:digest(study.REPEATS/'train128/features'/(a+'.npz')) for a in ARMS},physical_distinct_pngs=512,
        sizes=dict(train=128,background=4000,reference=2500),category_counts=dict(Counter(g.tolist())),
        within_prompt_response_l2_median=[float(np.median(nu)),float(np.median(nv))],
        within_prompt_response_l2_spearman=study.reliability(nu,nv)['spearman'],
        min_response_l2=float(min(nu.min(),nv.min())),near_zero_norm_tolerance=float(near),
        rows_with_any_near_zero_norm=int(np.count_nonzero((nu<=near)|(nv<=near))),
        distinct_prompt_same_category_mean_dot=within, matched_minus_distinct_same_category=float(same.mean()-within),
        same_category_control_fraction=float(within/energy.mean()),category_centered_cost_reliability=residual,
        full_finite_difference_mean_term_max_error=errors)
    store_result(OUT/'verification.json',result)
    return result


if __name__=='__main__':
    print(verify())
