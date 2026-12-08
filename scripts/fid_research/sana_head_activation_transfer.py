"""Measure frozen-head activation strength and image-FID direction on fitted and unseen native prefixes."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from safetensors import safe_open
from scipy.stats import spearmanr

from pixart_fid_cotangent import fid_cotangent
from pixart_poll_winner import store_result
import sana_paired_physical_heads as panel
from sana_mjhq_channel_optimizer import save_bank
from verify_deployment_table import gaussian_fid


read, digest, require = panel.read, panel.digest, panel.require
OUT = panel.OUT.parent / 'head_activation_transfer_v1'
ARMS = ('matched', 'anchored')


def sample120(rows, seed):
    categories = sorted({r['category'] for r in rows})
    chosen = []
    for category in categories:
        def key(i):
            return sha256(f"{seed}/{category}/{rows[i]['id']}".encode()).digest()
        pool = [i for i, r in enumerate(rows) if r['category'] == category]
        require(len(pool) == 40, 'Wrong fresh category size')
        chosen.extend(sorted(pool, key=key)[:12])
    require(len(set(chosen)) == 120, 'Wrong sample size')
    return np.sort(chosen)


def response_rms(guided, deltas):
    change = guided @ deltas.T
    return np.sqrt(np.mean(change.reshape(len(guided), 2, -1)**2, axis=(0, 2)))


def image_effects(stock, reference, alternatives):
    base, gradient = fid_cotangent(stock, reference)
    require(abs(base - gaussian_fid(stock, reference)) < 1e-7, 'Stock cotangent scored a different FID')
    grad_norm = np.linalg.norm(gradient, axis=1)
    measurements = {}
    for arm, alt in alternatives.items():
        delta = np.asarray(alt, dtype=np.float64) - stock
        length = np.linalg.norm(delta, axis=1)
        slope = np.einsum('ij,ij->i', gradient, delta)
        denom = grad_norm * length
        cosine = np.divide(slope, denom, out=np.full_like(slope, np.nan), where=denom>0)
        measurements[arm] = dict(feature_l2=length, cosine=cosine, first_order=slope,
                                 score=gaussian_fid(alt, reference))
    return base, grad_norm, measurements


def source(stage):
    directory = panel.panel.ANCHORED if stage == 'train' else panel.OUT
    if stage == 'train':
        rows = read(panel.cap.OUT / 'train120.json')
        selection = read(directory / 'selection.json')
        require(selection['features'] == digest(directory / 'features.npz'), 'Different fitting images')
        recorded = {a: s['fid120'] for a, s in selection['scores'].items()}
        root = directory / 'selection.json'
    else:
        rows = read(directory / 'confirm400.json')
        marker = (directory / 'verified.sha256').read_text().split()
        require(marker == [digest(directory/'completion.json'), panel.rel(directory/'completion.json')]
                and read(directory/'completion.json')['result'] == digest(directory/'result.json')
                and read(directory/'extraction.json')['bank'] == digest(directory/'features.npz'), 'Different paired confirmation')
        recorded = read(directory/'result.json')['scores']
        root = directory / 'completion.json'
    with np.load(directory / 'features.npz', allow_pickle=False) as f:
        require(f['ids'].tolist() == [r['id'] for r in rows], 'Feature rows out of order')
        bank = {a: f[a] for a in (*ARMS, 'reference', 'stock')}
    require(all(v.shape == (len(rows), 2048) and np.isfinite(v).all() for v in bank.values()), 'Incorrect image feature banks')
    return rows, bank, root, recorded


def run(stage):
    rows, bank, root, recorded = source(stage)
    weights = panel.weights('cpu')
    require(all(panel.head.word_ids(v) == read(panel.OUT/'implementation.json')['physical'][a] for a,v in weights.items()),
            'Changed frozen decomposition')
    stock = weights['stock']['weight'].double().numpy()
    deltas = np.concatenate([weights[a]['weight'].double().numpy()-stock for a in ARMS])
    strength = []
    receipts = []
    for r in rows:
        if stage == 'train':
            rec = panel.phys.marker(r)
            state = panel.phys.local(r, 'states')
            identity = read(rec)['tensors']
        else:
            rec = panel.receipt(r, 'captures')
            state = panel.tensor_path(r)
            identity = read(rec)['state']
        require(digest(state) == identity, 'Changed native terminal state')
        receipts.append(digest(rec))
        with safe_open(state, framework='pt', device='cpu') as f:
            h = f.get_tensor('hidden')
        require(tuple(h.shape) == (2,1024,2240) and str(h.dtype) == 'torch.bfloat16', 'Different native hidden layout')
        strength.append(response_rms(panel.phys.geom.guided_hidden(h), deltas))
    strength = np.asarray(strength)
    base, gradient_length, measurements = image_effects(bank['stock'], bank['reference'], {a:bank[a] for a in ARMS})
    require(abs(base-recorded['stock']) < 1e-7, 'Unmatched source stock FID')
    summary, arrays = {}, dict(ids=np.array([r['id'] for r in rows]), gradient_l2=gradient_length)
    for i, arm in enumerate(ARMS):
        m = measurements[arm]
        require(abs(m['score']-recorded[arm]) < 1e-7, 'Unmatched source alternate FID')
        summary[arm] = dict(fid=m['score'], delta=m['score']-base, first_order=float(m['first_order'].sum()),
                            median_velocity_rms=float(np.median(strength[:,i])), median_feature_l2=float(np.median(m['feature_l2'])),
                            finite_angles=int(np.isfinite(m['cosine']).sum()), median_cosine=float(np.nanmedian(m['cosine'])),
                            velocity_vs_feature_spearman=float(spearmanr(strength[:,i], m['feature_l2']).statistic))
        arrays[arm+'_velocity_rms'] = strength[:,i]
        for metric in ('first_order','feature_l2','cosine'):
            arrays[arm+'_'+metric] = m[metric]
    subsets = []
    if stage == 'fresh':
        for seed in range(16):
            ix = sample120(rows,seed)
            base120, _, m120 = image_effects(bank['stock'][ix], bank['reference'][ix], {a:bank[a][ix] for a in ARMS})
            subsets.append(dict(seed=seed, indices=ix.tolist(), stock=base120,
                        delta={a:m120[a]['score']-base120 for a in ARMS},
                        first_order={a:float(m120[a]['first_order'].sum()) for a in ARMS}))
    features = OUT / (stage+'_rows.npz')
    save_bank(features, **arrays)
    store_result(OUT / (stage+'.json'), dict(n=len(rows), stock=base, arms=summary, balanced120=subsets,
            inputs={panel.rel(p):digest(p) for p in (root, OUT/'design.md', Path(__file__), panel.OUT/'implementation.json')},
            capture_receipts=receipts, row_archive=digest(features)))
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['train','fresh'])
    run(parser.parse_args().stage)
