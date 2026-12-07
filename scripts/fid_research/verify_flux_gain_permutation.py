"""Recompute one complete antithetic permutation pair per FLUX model using SVD of a row factor."""
from pathlib import Path

import numpy as np

import flux_gain_permutation_fid as source
from verify_deployment_table import gaussian_fid
from verify_flux_prompt_gain import digest, read, require


def independent_pair(images, real):
    low, high = images['unit'], images['challenger']
    n = len(low)
    stack = np.vstack((low,high)).astype(np.float64)
    real = real.astype(np.float64)
    origin = real.mean(0)
    real -= origin
    real /= np.sqrt(len(real)-1)
    target_trace = np.vdot(real,real)
    stack -= origin
    compact = np.linalg.qr((stack @ real.T).T, mode='r').T

    def score(indices):
        rows = stack[indices]
        mean = rows.mean(0)
        centered = rows - mean
        cross = compact[indices]
        cross = (cross - cross.mean(0))/np.sqrt(n-1)
        trace = np.linalg.svd(cross, compute_uv=False).sum()
        return mean @ mean + np.vdot(centered,centered)/(n-1) + target_trace - 2*trace

    order = np.random.default_rng(source.SEED).permutation(n)
    changes = np.empty((2,n))
    for j,indices in enumerate([order,order[::-1]]):
        ids = np.arange(n)
        scores = [score(ids)]
        for i in indices:
            ids[i] += n
            scores.append(score(ids))
        changes[j,indices] = np.diff(scores)
    return n*changes.mean(0)


def verify():
    selection = read(source.OUT/'selection.json')
    with np.load(source.context.REAL,allow_pickle=False) as f:
        real = f['features']
    result = {}
    for model, fit in selection['models'].items():
        ids, images = source.input_bank(model,'train')
        require(ids==fit['ids'], 'Different training IDs')
        pair = independent_pair(images,real)
        err = float(np.abs(pair-np.array(fit['pair_contributions'][0])).max())
        route = np.asarray(fit['oof_predict'])<0
        fid = gaussian_fid(np.where(route[:,None],images['challenger'],images['unit']),real)
        require(err<1e-7 and abs(fid-fit['scores']['adaptive'])<1e-7,'Training FID or marginal mismatch')
        result[model] = dict(two_paths_max_scaled_error=err, independent_oof_fid=fid)
    path = source.OUT/'schnell_holdout.json'
    ids, data = source.input_bank('schnell','holdout')
    record = read(path)
    mask = np.asarray(record['selected'])
    require(ids==record['ids'], 'Wrong holdout IDs')
    selected = gaussian_fid(np.where(mask[:,None],data['challenger'],data['unit']),data['reference'])
    require(abs(selected-record['statistics']['scores']['selected'])<1e-7,'Different selected PNG bank')
    source.context.save(source.OUT/'verification.json',dict(selection=digest(source.OUT/'selection.json'),
                        holdout=digest(path),implementation=digest(Path(__file__)),models=result,independent_selected=selected))


if __name__ == '__main__':
    verify()
