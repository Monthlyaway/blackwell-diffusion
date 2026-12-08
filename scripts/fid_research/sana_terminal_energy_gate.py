"""Select a per-prompt terminal velocity-energy gate by image FD on archived physical PNGs."""
import argparse
from hashlib import sha256
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open

from pixart_poll_winner import store_result
from sana_terminal_blend import reference_banks
from sana_terminal_blend_register import CAPTURE, OUT as BLEND, ROOT, SOURCE, read, require, sha
from sana_terminal_image_response import guided, tensor_sha
from search_fid_features import fid_terms
from verify_deployment_table import gaussian_fid


OUT = ROOT / 'results/sana/terminal_energy_gate_v1'
POLICIES = ('stock', 'always_minus_half', 'low_energy_minus_half', 'high_energy_minus_half')


def protocol():
    verifier = read(BLEND / 'feature_verification.json')
    receipts = {
        'source': BLEND / 'result.json', 'fitted': BLEND / 'fit.json',
        'feature_archive': BLEND / 'features.npz', 'verifier': Path(__file__).with_name('verify_sana_terminal_blend_features.py'),
        'independent_fid': Path(gaussian_fid.__code__.co_filename),
    }
    require(all(sha(path) == verifier[k] for k, path in receipts.items()), 'Changed upstream per-PNG feature verification')
    design = read(BLEND / 'design.json')['design']
    binding = read(CAPTURE / 'fit/binding.json')
    calibration = ROOT / 'artifacts/data/calibration.json'
    require(design['capture_receipts'] == binding['ordered_receipts'] and all(design[k] == binding[k] for k in ('fit', 'heldout'))
            and len(design['fit']) == len(design['heldout']) == 8 and len(set(design['fit'] + design['heldout'])) == 16,
            'Changed source capture split')
    for path in [CAPTURE / 'fit/binding.json', SOURCE / 'render.json', SOURCE / 'scoring_inputs.json', calibration]:
        require(sha(path) == design['sources'][str(path.relative_to(ROOT))], 'Different source data')
    info = read(SOURCE / 'scoring_inputs.json')
    require(verifier['anchors'] == info['anchor_features_sha256'] and verifier['training_reference'] == info['real_fit_sha256'],
            'Changed FID populations')
    paths = [*receipts.values(), BLEND/'feature_verification.json', BLEND/'design.json', BLEND/'implementation.json',
             CAPTURE/'fit/binding.json', SOURCE/'render.json', SOURCE/'scoring_inputs.json', calibration, Path(__file__),
             Path(fid_terms.__code__.co_filename), Path(reference_banks.__code__.co_filename), Path(guided.__code__.co_filename)]
    spec = dict(fit=design['fit'], heldout=design['heldout'], candidates_in_tie_order=list(POLICIES),
                inputs={str(p.relative_to(ROOT)):sha(p) for p in paths}, anchor_features=verifier['anchors'],
                real_features=verifier['training_reference'], cfg=4.5, anchor_rows=400, appended_rows=8, reference_rows=2500,
                energy='At the 19th and 20th states of the same original prefix, form each guided velocity in FP32 from that realization. Subtract in FP32 and take the FP64 mean of the squared difference across all elements.',
                threshold='Median of the eight first-realization fit energies, averaging the two center values. Low includes equality. Use this same threshold for both held-out realizations, each using its own velocities.',
                action='At the last step use v20 + a * (v19 - v20), a=0 or -0.5. Select the exact feature of the matching previously decoded 1024 RGB PNG for that prompt and realization.',
                objective='Minimize exact full-rank empirical image FD of fixed MJHQ anchor and selected QDiff images vs real MJHQ training images. Break ties by candidate order. Verify independently with QR/SVD.',
                scope='Retrospective mechanism study on a previously used QDiff-COCO fit/holdout split. Existing two terminal realizations on the same states, sharing a stock trajectory prefix. No new renders or GPU latency measurement.')
    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT/'protocol.json').exists():
        require(not any((OUT/name).exists() for name in ('selection.json', 'result.json')), 'Missing frozen protocol')
    store_result(OUT/'protocol.json', spec)
    return spec


def policy_mask(policy, energies, threshold):
    low = np.asarray(energies) <= threshold
    return dict(zip(POLICIES, (np.zeros_like(low), np.ones_like(low), low, ~low), strict=True))[policy]


def physical_rows(split, run, spec, archived):
    ids = spec[split]
    binding = read(CAPTURE/'fit/binding.json')
    calibration = {r['id']:r for r in read(ROOT/'artifacts/data/calibration.json')}
    old = read(SOURCE/'render.json')
    all_ids = spec['fit'] + spec['heldout']
    arms = ('stock', 'grid_-0.5' if split == 'fit' else 'image_fd')
    prefix = f'{split}_{run}_'
    details = []
    with np.load(BLEND/'features.npz', allow_pickle=False) as bank:
        require(bank[split+'_ids'].tolist() == ids, 'Feature ID order differs')
        matrices = [bank[prefix+a] for a in arms]
    require(all(x.shape == (8,2048) and x.dtype == np.float32 and np.isfinite(x).all() for x in matrices), 'Bad image features')
    for j, key in enumerate(ids):
        row, i = calibration[key], all_ids.index(key)
        path = CAPTURE/'captures'/(row['filename']+'.json')
        capture = read(path)
        source_row = SOURCE/'rows'/(row['filename']+'.json')
        require(row['source'] == 'qdiff-coco' and sha(source_row) == old['row_sha256'][i]
                and sha(path) == binding['ordered_receipts'][i] and sha(ROOT/capture['file']) == capture['sha256']
                and (capture['id'], capture['seed'], capture['run']) == (key, row['seed'], binding['run']), 'Different capture or PNG source')
        with safe_open(ROOT/capture['file'], framework='pt', device='cpu') as raw:
            native = raw.get_slice(run)
            require(native.get_shape() == [20,2,32,32,32], 'Wrong native trajectory dimensions')
            v19, v20 = (guided(v, spec['cfg']) for v in native[18:20])
        delta = v19-v20
        energy = float(delta.double().square().mean())
        require(np.isfinite(energy), 'Nonfinite velocity energy')
        records = []
        for a, arm, matrix in zip((0., -.5), arms, matrices, strict=True):
            r = archived['rows'][arm][j]
            check = (r['id'], r['seed'], r['generation'], r['coefficient'], r['flow'])
            require(check == (key, row['seed'], run, a, tensor_sha(v20 + a*delta)) and r['design'] == sha(BLEND/'design.json')
                    and r['implementation'] == sha(BLEND/'implementation.json') and r['source_row_sha256'] == old['row_sha256'][i]
                    and sha(ROOT/r['image']) == r['png_sha256'] and sha256(matrix[j].tobytes()).hexdigest() == r['feature_sha256'],
                    'PNG, guided velocity or extracted feature differs')
            with Image.open(ROOT/r['image']) as im:
                require((im.format, im.mode, im.size) == ('PNG', 'RGB', (1024,1024)), 'Wrong physical image')
            records.append({k:r[k] for k in ('image', 'png_sha256', 'feature_sha256', 'flow', 'latent')})
        details.append(dict(id=key, seed=row['seed'], energy=energy, capture_receipt=binding['ordered_receipts'][i],
                            source_row=old['row_sha256'][i], stock=records[0], minus_half=records[1]))
    return matrices, details, [archived['fd'][a] for a in arms]


def evaluate(matrices, details, controls, threshold, anchor, real):
    stock, minus_half = matrices
    energies = [r['energy'] for r in details]
    scores = {}
    for policy in POLICIES:
        mask = policy_mask(policy, energies, threshold)
        generated = np.concatenate((anchor, np.where(mask[:,None], minus_half, stock)))
        terms = fid_terms(generated, real)
        independent = gaussian_fid(generated, real)
        require(abs(terms['fid']-independent) < 1e-7, 'Independent image FD mismatch')
        scores[policy] = dict(minus_half_mask=mask.tolist(), fd=terms['fid'], independent_fd=independent,
                              mean_term=terms['mean_squared_distance'], covariance_term=terms['covariance_distance'])
    require(all(abs(scores[p]['fd']-v) < 1e-7 for p,v in zip(POLICIES[:2], controls, strict=True)), 'Unreproduced stock or blend FD')
    for v in scores.values():
        v.update(minus_stock=v['fd']-scores['stock']['fd'], minus_always_half=v['fd']-scores['always_minus_half']['fd'])
    return dict(rows=details, policies=scores)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('register', 'fit', 'evaluate', 'run'), default='run', nargs='?')
    stage = cli.parse_args().stage
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Run CPU-only')
    torch.set_num_threads(3)
    spec = protocol()
    if stage == 'register':
        return
    anchor, real = reference_banks()
    require((anchor.shape,real.shape) == ((400,2048),(2500,2048)), 'Incorrect reference populations')
    if stage in ('fit', 'run'):
        fit = read(BLEND/'fit.json')
        require(fit['fit_ids'] == spec['fit'] and fit['grid']['grid_-0.5'] == -.5 and fit['grid']['stock'] == 0., 'Wrong training grid')
        matrices, rows, controls = physical_rows('fit', 'native', spec, fit['fit'])
        threshold = float(np.median([r['energy'] for r in rows]))
        training = evaluate(matrices, rows, controls, threshold, anchor, real)
        winner = min(POLICIES, key=lambda k:training['policies'][k]['fd'])
        store_result(OUT/'selection.json', dict(protocol=sha(OUT/'protocol.json'), threshold=threshold, winner=winner, training=training))
    if stage in ('evaluate', 'run'):
        choice = read(OUT/'selection.json')
        require(choice['protocol'] == sha(OUT/'protocol.json') and choice['winner'] == min(POLICIES, key=lambda p:choice['training']['policies'][p]['fd'])
                and choice['threshold'] == np.median([r['energy'] for r in choice['training']['rows']]), 'Changed fit choice')
        measured = read(BLEND/'result.json')
        require(measured['heldout_ids'] == spec['heldout'] and measured['fit'] == sha(BLEND/'fit.json')
                and measured['coefficients']['image_fd'] == -.5, 'Different source suffix')
        test = {}
        for run in ('native', 'native_repeat'):
            data = physical_rows('heldout', run, spec, measured['image'][run])
            test[run] = evaluate(*data, choice['threshold'], anchor, real)
        store_result(OUT/'result.json', dict(selection=sha(OUT/'selection.json'), protocol=sha(OUT/'protocol.json'), heldout=test,
                     winner=choice['winner'], selected_minus_stock={k:v['policies'][choice['winner']]['minus_stock'] for k,v in test.items()}))


if __name__ == '__main__':
    with torch.inference_mode():
        main()
