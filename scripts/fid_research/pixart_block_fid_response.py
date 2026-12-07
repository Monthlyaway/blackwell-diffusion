"""Measure how covariance block estimation changes real-image FID supervision on frozen PixArt trajectories."""
from pathlib import Path

import numpy as np

from audit_next_round_data import lexical
from block_gaussian_fid import BlockFID, pooled_basis
from pixart_fid_context import agreement, ordered_by_category
from pixart_fid_cotangent import fid_cotangent
from pixart_large_real_fit import CACHE, MATCHED, OUT as FID, PARENT, REAL, real_bank
from pixart_large_real_kid_fit import OUT as KID, baseline_receipts, physical_bank
from pixart_last_step_fit import read
from pixart_reference_response import cosine
from pixart_terminal_gradient import digest, record
from selector_rank_audit import DATA, source
from search_fid_features import fid_terms

OUT = PARENT.parent / 'block_fid_response_v1'
SEED = 2026120757
WIDTH = 16


def basis_bank():
    history = read(DATA/'test5000.json')
    forbidden = []
    for path in [REAL/'manifest.json', *[REAL.parent/(name+'.json') for name in
                 ('anchor1000','search400','verification2000','final5000')]]:
        forbidden.extend(read(path))
    ids = {r['id'] for r in forbidden}
    prompts = {lexical(r['prompt']) for r in forbidden}
    indices = [i for i,r in enumerate(history) if r['id'] not in ids and lexical(r['prompt']) not in prompts]
    x, signature = source('mjhq', history)
    if len(indices) < 4096:
        raise ValueError('Insufficient disjoint historical real images to estimate a full basis')
    real = x[indices]
    # Repeating the same source yields its ordinary within-source sample covariance.
    return pooled_basis(real, real), dict(cache_sha256=signature, count=len(indices),
        manifest_sha256=digest(DATA/'test5000.json'), ids=[history[i]['id'] for i in indices])


def compare_subsets(base, delta, labels, target, target_labels, basis):
    rng = np.random.default_rng(SEED)
    records = []
    for rep in range(8):
        order = ordered_by_category(labels, rng)
        real_order = ordered_by_category(target_labels, rng)
        query = order[:, :2].ravel()
        panels = [np.r_[query, order[:, start:start+19].ravel()] for start in (2,21)]
        refs = [target[real_order[:, j*125:(j+1)*125].ravel()] for j in range(2)]
        results = {'standard': [], 'blocked': []}
        for ref in refs:
            block = BlockFID(basis, ref, width=WIDTH)
            for ix in panels:
                for name, grad in [('standard',fid_cotangent(base[ix],ref)[1]),
                                   ('blocked', block.score_gradient(base[ix])[1])]:
                    results[name].append(grad[:len(query)])
        for name, g in results.items():
            for varied, pairs in dict(real=[(0,2),(1,3)], generated=[(0,1),(2,3)], both=[(0,3),(1,2)]).items():
                pairs = [agreement(g[a],g[b],delta[query]) for a,b in pairs]
                records.append(dict(repeat=rep,objective=name,varied=varied,
                               **{k:float(np.mean([p[k] for p in pairs])) for k in pairs[0]}))
    return records


def main():
    train = read(PARENT/'fit_manifest.json')
    real_rows = read(REAL/'manifest.json')
    target = real_bank(real_rows)
    receipts = baseline_receipts(train)
    base = np.stack([r['feature'].reshape(-1).numpy() for r in receipts]).astype(np.float64)
    basis, basis_identity = basis_bank()
    block = BlockFID(basis,target,WIDTH)
    block0, grad_block = block.score_gradient(base)
    full0, grad_full = fid_cotangent(base,target)
    if abs(full0 - read(FID/'fit_selection.json')['training'][0]['fid']) > 1.e-7:
        raise ValueError('Baseline does not reproduce the registered training FID')
    curves, signatures = {}, {}
    for name, folder in [('matched_FID',MATCHED), ('large_FID',FID), ('large_KID',KID)]:
        lock = read(folder/'fit_selection.json')
        signatures[name] = digest(folder/'fit_selection.json')
        curve = []
        for i, step in enumerate(lock['training']):
            x = physical_bank(folder,step['weight'],train,receipts) if i else base
            d = x-base
            if name=='matched_FID' and i==lock['fit_winner_index']:
                displacement = d
            curve.append(dict(fraction=step['fraction'], weight=step['weight'],
                standard_delta=fid_terms(x,target)['fid']-full0, blocked_delta=block.score(x)-block0,
                linear_standard=float(np.vdot(grad_full,d)),linear_blocked=float(np.vdot(grad_block,d))))
        curves[name] = curve
    eps = 1.e-3
    difference = (block.score(base+eps*displacement)-block.score(base-eps*displacement))/(2*eps)
    analytic = float(np.vdot(grad_block,displacement))
    if abs(difference-analytic)>1.e-6:
        raise ArithmeticError('Block derivative fails physical endpoint finite difference')
    draws = compare_subsets(base,displacement,np.array([r['category'] for r in train]),target,
                            np.array([r['category'] for r in real_rows]),basis)
    medians = {}
    for name in ('standard','blocked'):
        medians[name] = {}
        for varied in ('real','generated','both'):
            matching = [r for r in draws if r['varied']==varied and r['objective']==name]
            medians[name][varied] = {k:float(np.median([r[k] for r in matching])) for k in
                                     ('cosine','endpoint_slope_cosine','row_slope_sign_agreement')}
    record(OUT/'response.json', dict(implementation_sha256=digest(Path(__file__)), metric_sha256=digest(
        Path(__file__).with_name('block_gaussian_fid.py')), train_sha256=digest(PARENT/'fit_manifest.json'),
        target_sha256=digest(CACHE),fit_selections=signatures, basis=basis_identity, seed=SEED, block_width=WIDTH,
        standard0=full0, blocked0=block0, gradient_cosine=cosine(grad_block,grad_full), curves=curves,
        finite_difference=difference, analytic=analytic, stability_medians=medians, draws=draws,
        scope='CPU on original 400 terminal trajectories. Basis uses historical real images only, separately '
              'from the 2500 fit references, training, development and registered verification/final panels. '
              'For stability, fix 20 query images, vary 190 generated companions and/or 1250 real images. '
              'Balance categories and use mutually disjoint replacement cohorts within each repeat. Realized '
              'directions come from previous FID/KID training. Full mean and within-block Bures terms cover '
              'all 2048 channels, omitting cross-block covariance. Validation images were not scored.'), immutable=True)


if __name__=='__main__':
    main()
