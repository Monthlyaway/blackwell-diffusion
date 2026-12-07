"""Measure how reference size, extra native examples and a second stock run change the image-FID gradient."""
from itertools import combinations
from pathlib import Path

import numpy as np

from audit_next_round_data import lexical
from pixart_fid_cotangent import fid_cotangent
from pixart_poll_winner import store_result
from sana_mjhq_channel_optimizer import save_bank
from sana_terminal_blend import reference_banks
from verify_deployment_table import gaussian_fid
from verify_flux_prompt_gain import ROOT, digest, read, require


SANA = ROOT / 'results/sana'
HEAD = SANA / 'physical_head_fid_v1'
OTHER = SANA / 'mjhq_channel_gradient_v1'
OUT = SANA / 'physical_head_distribution_v1'
SOURCE = SANA / 'terminal_image_response_v1/scoring_inputs.json'


def cohorts():
    paths = {
        'fit': OTHER / 'train120.json',
        'background': ROOT / read(SOURCE)['anchor_manifest'],
        'real': ROOT / 'results/fid_protocol/real_fit2500/manifest.json',
        'holdout': SANA / 'public_cfg_image_fid_v1/confirm400.json',
        'final': ROOT / 'results/fid_protocol/final5000.json',
    }
    groups = {k: read(p) for k, p in paths.items()}
    for field in ('id', 'filename', 'prompt', 'reference_image'):
        seen = {}
        for name, rows in groups.items():
            values = {r[field] for r in rows}
            if field == 'prompt':
                values = {lexical(v) for v in values}
            elif field == 'reference_image':
                values = {digest(Path(v)) for v in values}
            seen[name] = values
        for a, b in combinations(seen, 2):
            require(not seen[a].intersection(seen[b]), f'Overlapping {field} for {a} and {b}')
    return groups['fit'], paths


def physical_banks(rows):
    ids = [r['id'] for r in rows]
    features = HEAD / 'selection_features.npz'
    require(read(HEAD / 'selection.json')['features'] == digest(features), 'Changed physical features')
    with np.load(features, allow_pickle=False) as f:
        require(f['ids'].tolist() == ids, 'Physical prompt order differs')
        stock, changed, real = [f[k].astype(np.float64) for k in ('stock', 'candidate', 'reference')]
    repeat = OTHER / 'stock_features.npz'
    require(read(OTHER / 'stock_fid.json')['features_sha256'] == digest(repeat), 'Changed separate stock realization')
    with np.load(repeat, allow_pickle=False) as f:
        require(f['ids'].tolist() == ids and np.array_equal(f['reference'], real), 'Unpaired separate stock realization')
        second = f['generated'].astype(np.float64)
    return stock, changed, second, real


def gradient_geometry(stock, changed, repeat, target, background):
    n = len(stock)
    extend = lambda x: np.concatenate((background, x), axis=0)
    base, full = fid_cotangent(extend(stock), target)
    rep_fid, rep_full = fid_cotangent(extend(repeat), target)
    cot, rep_cot = full[-n:], rep_full[-n:]
    actual = gaussian_fid(extend(changed), target)
    require(abs(base - gaussian_fid(extend(stock), target)) < 1e-7 and
            abs(rep_fid - gaussian_fid(extend(repeat), target)) < 1e-7, 'Two independent full FID evaluations differ')
    displacement = changed - stock
    def contribution(gradient):
        return np.einsum('ij,ij->i', gradient, displacement)
    own, other = contribution(cot), contribution(rep_cot)
    return (dict(stock=base, candidate=actual, repeat=rep_fid, measured_delta=actual-base,
                 full_first_order=float(own.sum()), repeat_first_order=float(other.sum()),
                 cosine_between_stock_cotangents=cosine(cot, rep_cot),
                 per_prompt_first_order_pearson=float(np.corrcoef(own, other)[0, 1]),
                 per_prompt_first_order_sign_agreement=float(np.mean(np.sign(own) == np.sign(other))),
                 n_generated=len(stock)+len(background), n_reference=len(target)),
            cot, rep_cot, own, other)


def cosine(x, y):
    den = np.linalg.norm(x) * np.linalg.norm(y)
    return float(np.vdot(x, y)/den) if den else None


def run():
    rows, manifests = cohorts()
    stock, candidate, repeat, matched = physical_banks(rows)
    anchors, train_real = reference_banks()
    require(anchors.shape==(400, 2048) and train_real.shape==(2500, 2048), 'Unexpected anchor or target')
    require(read(OTHER/'holdout_protocol.json')['stock_transformer'] ==
            read(SANA/'public_nvfp4_baseline_v1/protocol.json')['physical']['public_nvfp4'], 'Different stock release')
    OUT.mkdir(exist_ok=True)
    archives = {'ids': np.array([r['id'] for r in rows])}
    distance = np.linalg.norm(candidate-stock, axis=1)
    repeat_distance = np.linalg.norm(repeat-stock, axis=1)
    stats = dict(median_candidate_l2=float(np.median(distance)), median_stock_repeat_l2=float(np.median(repeat_distance)),
                 candidate_energy_over_stock_repeat_energy=float(np.vdot(distance, distance)/np.vdot(repeat_distance, repeat_distance)),
                 zero_candidate_rows=int((distance == 0).sum()), zero_stock_repeat_rows=int((repeat_distance == 0).sum()))
    archives.update(candidate_displacement_l2=distance, stock_repeat_displacement_l2=repeat_distance)
    estimates, directions = {}, {}
    for key, reference, bg in [('matched',matched,stock[:0]),('large_real',train_real,stock[:0]),
                               ('large_real_and_stock',train_real,anchors)]:
        estimates[key], cot, recot, own, other = gradient_geometry(stock, candidate, repeat, reference, bg)
        archives[key+'_stock_vjp'] = own
        archives[key+'_repeat_vjp'] = other
        directions[key] = cot
    saved = read(HEAD/'selection.json')['scores']
    require(all(abs(estimates['matched'][k]-saved[k])<1e-7 for k in ('stock','candidate')), 'FID120 did not reproduce')
    pair_cosines = {a+'__'+b:cosine(directions[a],directions[b]) for a,b in combinations(directions,2)}
    data = OUT/'per_prompt.npz'
    save_bank(data, **archives)
    files = [*manifests.values(), SOURCE, HEAD/'selection_features.npz', HEAD/'selection.json', OTHER/'stock_features.npz',
             OTHER/'stock_fid.json', Path(__file__), Path(fid_cotangent.__code__.co_filename), Path(reference_banks.__code__.co_filename)]
    store_result(OUT/'result.json', dict(source_sha256={str(p.resolve().relative_to(ROOT)):digest(p) for p in files},
               per_prompt=digest(data), n=120, feature_distance=stats, objectives=estimates, objective_cotangent_cosines=pair_cosines))


if __name__ == '__main__':
    run()
