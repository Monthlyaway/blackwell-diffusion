"""Confirm a fixed-real-reference PixArt FID optimizer on ordinary native trajectories."""
import argparse
from datetime import datetime, timezone
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
from safetensors.torch import load_file
import torch

from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import ImageEvaluator
from blackwell_quant.runtime import ROOT, embedding_provenance, encode_manifest, encoder_cache_key, load_pipeline, replace_layers
from confirm_pixart_terminal import policy
from paired_fid_sensitivity import feature_data
from pixart_bias_search import score_precision
from pixart_last_step_fit import CONFIG, STATE, read, sha_tensor
from pixart_last_step_paired2000 import T5, groups, objhash, paired_estimates
from pixart_terminal_gradient import digest, record
import pixart_up_confirm as native
from run_experiments import state_fingerprint
from search_fid_features import cache_features, fid_terms
from single_image_io import atomic_save_png

DATA = ROOT / 'results/pixart'
FIT = DATA / 'large_real_shrunk_fid400_v1'
OUT = DATA / 'large_real_shrunk_confirm800_v1'
PRIOR = DATA / 'shrunk_up_confirm800_v1'
OLD_FIT = DATA / 'fullpanel_shrunk_fid400_v1'
N = 800


def register():
    source = PRIOR / 'preregistration.json'
    prior = read(source)['design']
    manifest = PRIOR / 'manifest.json'
    rows = read(manifest)
    if (len(rows) != N or digest(manifest) != prior['manifest_sha256']
            or objhash(groups(rows).tolist()) != prior['deletion_groups_sha256']
            or prior['scoring'] != policy() or digest(CONFIG) != prior['native_config_sha256']):
        raise ValueError('Prior panel or registered scoring changed')
    design = dict(n=N, prior_protocol_sha256=digest(source), manifest_sha256=digest(manifest),
                  deletion_groups_sha256=prior['deletion_groups_sha256'], scoring=prior['scoring'],
                  prior_selection_sha256=digest(OLD_FIT/'selection.json'), prior_execution_sha256=digest(PRIOR/'execution.json'),
                  fit_directory=FIT.name, training='400 training prompts, fixed 2500 real references, shrinkage of the '
                  'step-20 rank32 up VJP. One winner chosen by actual training FID. Prior and new share the same original.',
                  fit_gate='Advance only a nonzero physical fit winner with standalone rerank FID160 below SVD32 by more than 1e-6.',
                  comparison='One ordinary native trajectory per prompt with frozen step-20 up. Compare to stored original '
                  'and ordinary_last_step (old shrinkage) plus reference features from the prior 800. Each arm has '
                  'independent native reductions. Identical prompts, seeds, pretrained model, size 1024, steps 20, CFG 4.5.',
                  equivalence='On the first two measured candidate trajectories, capture and replay the FF, terminal '
                  'latent, VAE output, and RGB. Publish those same ordinary output PNGs after checking equality.',
                  uncertainty='Identical category-balanced ten delete-groups in the registered prior 800. Paired t(9) '
                  'intervals for new minus each control, conditional on realized trajectories, unadjusted.',
                  latency='Three warmup and ten timed paired prompts alternating ordinary candidate and original. '
                  'Include hook installation, weight switch/restore, cached embedding, denoiser, VAE and PIL.',
                  final_gate='Both new-minus-original and new-minus-old-shrink ordinary FID800 must be strictly negative '
                  'and median candidate/original latency at most 1.05. Publish all observed contrasts and intervals.',
                  data_use='Prospective third ordinary arm on a shared confirmation panel. New fitting and parameter '
                  'selection use separate rows. Reused controls are hashed at scoring. No new threshold tuned on FID800.')
    path = OUT / 'preregistration.json'
    if path.exists():
        if read(path)['design'] != design:
            raise ValueError('Fixed-reference confirmation design changed')
    else:
        candidates = (FIT/'fit_selection.json', FIT/'frozen_up.safetensors', FIT/'selection.json', FIT/'features')
        if any(p.exists() for p in candidates) or any(
                (d/f).exists() for d in DATA.glob('*confirm800_v1') for f in ('fid.json', 'features')):
            raise ValueError('Register before candidate images, freezing or any FID800 feature bank / score')
        record(path, dict(registered_utc=datetime.now(timezone.utc).isoformat(), design=design), immutable=True)
    record(OUT / 'manifest.json', rows, immutable=True)
    return rows, prior


def winner():
    selection = read(FIT/'selection.json')
    fit = read(FIT/'fit_selection.json')
    checkpoint = FIT/'frozen_up.safetensors'
    fields = ('design_sha256', 'training', 'fit_winner_index', 'fraction', 'checkpoint_sha256')
    if (any(fit[k] != selection[k] for k in fields)
            or selection['fit_selection_sha256'] != digest(FIT/'fit_selection.json')
            or selection['design_sha256'] != digest(FIT/'design.json')
            or selection['checkpoint_sha256'] != digest(checkpoint)):
        raise ValueError('Inconsistent frozen fit or selection')
    trials = fit['training']
    losses = np.asarray([r['fid'] for r in trials], dtype=float)
    fractions = np.asarray([r['fraction'] for r in trials], dtype=float)
    weights = load_file(str(checkpoint), device='cpu')
    if (not len(trials) or not np.isfinite(losses).all() or not np.isfinite(fractions).all() or fractions[0] != 0
            or len(set(fractions)) != len(trials) or set(weights) != {'original_up', 'logical_up'}
            or any(t.shape != (1152,32) or t.dtype != torch.bfloat16 or not torch.isfinite(t).all()
                   for t in weights.values())):
        raise ValueError('Invalid training candidates or weights')
    i = int(np.argmin(losses))
    valid, base = selection['rerank_fid'], selection['rerank_baseline_fid']
    lower = valid < base-1e-6
    old_fit = read(OLD_FIT/'selection.json')
    if (not np.isfinite([valid, base]).all() or i != selection['fit_winner_index'] or fractions[i] != selection['fraction']
            or trials[i]['weight'] != sha_tensor(weights['logical_up']) or trials[0]['weight'] != sha_tensor(weights['original_up'])
            or trials[0]['weight'] != old_fit['training'][0]['weight']
            or abs(old_fit['rerank_baseline_fid'] - base) > 1e-6
            or type(selection['run_independent']) is not bool or lower != selection['run_independent']
            or (lower and torch.equal(weights['logical_up'], weights['original_up']))):
        raise ValueError('Training winner, held-out gate or native original differs')
    return selection, weights


def load_controls(rows, scoring):
    end = read(PRIOR/'completion.json')
    quality = read(PRIOR/'fid.json')
    if (end['status'] != 'measured' or end['rendered_triples'] != N or quality['n'] != N
            or end['run'] != digest(PRIOR/'execution.json') or quality['run'] != end['run']
            or end['preregistration_sha256'] != digest(PRIOR/'preregistration.json')
            or end['fid_sha256'] != digest(PRIOR/'fid.json') or end['latency_sha256'] != digest(PRIOR/'latency.json')
            or end['selection_sha256'] != digest(OLD_FIT/'selection.json')
            or end['checkpoint_sha256'] != digest(OLD_FIT/'frozen_up.safetensors')):
        raise ValueError('Missing or changed measured shrinkage confirmation')
    arrays, hashes = {}, {}
    for arm in ('original', 'ordinary_last_step', 'reference'):
        path = PRIOR/'features'/(arm+'.npz')
        checksum = digest(path)
        ids, matrix, src = feature_data(path)
        if (quality['feature_sha256'][arm] != checksum or ids.tolist() != [r['id'] for r in rows]
                or matrix.dtype != np.float32 or src['run'] != end['run'] or src['source'] != arm
                or src['ordered_receipts_sha256'] != quality['ordered_receipts_sha256']
                or any(src[k] != v for k,v in scoring.items())):
            raise ValueError(f'Feature cache mismatch for prior {arm}')
        arrays[arm], hashes[arm] = matrix, checksum
    for arm in ('original', 'ordinary_last_step'):
        fid = fid_terms(arrays[arm], arrays['reference'])['fid']
        if not np.isclose(fid, quality['scores'][arm]['fid'], atol=1e-7, rtol=0):
            raise ValueError(f'Prior ordinary FID changed for {arm}')
    return arrays, hashes


def exact_render(ctrl, row, weights, evaluator):
    from pixart_terminal_packed import pilot
    from pixart_terminal_up import forward
    captured = []

    def observe(pipe, model, sample, size, steps):
        cap, image = native.capture_packed(pipe, sample, steps, size)
        captured.append(cap)
        return image

    with patch.object(native, 'generate_one', observe):
        image = ctrl.render('ordinary_last_step', row)
    cap, = captured
    ff, _, latent, decoded, replay, _, _ = forward(ctrl.pipe, cap, weights['logical_up'], evaluator)
    for key, value in (('ff', ff), ('x0', latent), ('decoded', decoded)):
        pilot.exact_tensor(key, value, cap[key].to(value.device))
    if not np.array_equal(np.asarray(image), np.asarray(replay)):
        raise ValueError('Candidate ordinary RGB and packed replay differ')
    return image


def render(rows, ctrl, weights, evaluator, run):
    images = []
    ordered = []
    for i, row in enumerate(rows):
        file = OUT/'ordinary_last_step'/(row['filename']+'.png')
        receipt = OUT/'rows'/(row['filename']+'.json')
        check = i < 2
        expected = dict(run=run, id=row['id'], seed=row['seed'], same_trajectory_replay_checked=check)
        saved = read(receipt) if receipt.exists() else None
        if saved and any(saved[k] != v for k,v in expected.items()):
            raise ValueError(f'Changed candidate row identity at {receipt}')
        if not saved or not file.exists() or digest(file) != saved['png_sha256']:
            image = exact_render(ctrl, row, weights, evaluator) if check else ctrl.render('ordinary_last_step', row)
            file.parent.mkdir(exist_ok=True, parents=True)
            atomic_save_png(image, file)
            record(receipt, dict(**expected, png_sha256=digest(file)))
            if (i+1) % 25 == 0:
                print('FIXED-REAL ORDINARY', i+1, '/', len(rows), flush=True)
        images.append(file)
        ordered.append(digest(receipt))
    return images, objhash(ordered)


def execute(rows, prior):
    selection, weights = winner()
    evidence = dict(preregistration_sha256=digest(OUT/'preregistration.json'),
                    selection_sha256=digest(FIT/'selection.json'), checkpoint_sha256=selection['checkpoint_sha256'],
                    implementation_sha256=digest(OUT/'implementation.json'))
    if not selection['run_independent']:
        record(OUT/'completion.json', dict(**evidence, status='not_advanced', rendered=0,
               rerank_fid=selection['rerank_fid'], rerank_baseline_fid=selection['rerank_baseline_fid']), immutable=True)
        return
    controls, hashes = load_controls(rows, prior['scoring'])
    images_root = ROOT/'artifacts/models/pixart'
    if (state_fingerprint(STATE) != prior['native_state_fingerprint']
            or embedding_provenance('pixart')['sha256'] != prior['encoder']
            or any(digest(images_root/k) != v for k,v in prior['model_files'].items())
            or any(digest(ROOT/'src/blackwell_quant'/k) != v for k,v in read(CONFIG)['runtime_sha256'].items())):
        raise ValueError('Native parent, model or text encoder changed')
    exclusive()
    if torch.cuda.get_device_capability() != (12,0) or '5090' not in torch.cuda.get_device_name():
        raise ValueError('Expected the RTX 5090')
    torch.set_num_threads(4)
    cache = encode_manifest('pixart', rows, encoder_override=str(T5))
    embedding = objhash([digest(cache/(encoder_cache_key(r)+'.pt')) for r in rows])
    old = read(PRIOR/'execution.json')
    math_settings = dict(matmul_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32)
    if embedding != old['ordered_embedding_sha256'] or math_settings != old['math_settings']:
        raise ValueError('Embedding or generation math differs from controls')
    record(OUT/'execution.json', dict(**evidence, prior_completion_sha256=digest(PRIOR/'completion.json'),
           controls_sha256=hashes, ordered_embedding_sha256=embedding, gpu=torch.cuda.get_device_name(),
           math_settings=math_settings), immutable=True)
    run = digest(OUT/'execution.json')
    pipe = load_pipeline('pixart')
    replace_layers(pipe.transformer, STATE, 'native')
    pipe.transformer.eval().requires_grad_(False)
    pipe.vae.eval().requires_grad_(False)
    ctrl = native.InstalledUp(pipe, weights['original_up'], weights['logical_up'])
    evaluator = ImageEvaluator(device='cuda', batch_size=8)
    files, receipts = render(rows, ctrl, weights, evaluator, run)
    with score_precision():
        feature_file = OUT/'features/ordinary_last_step.npz'
        candidate = cache_features(feature_file, evaluator, rows, files, prior['scoring'],
            dict(run=run, source='ordinary_last_step', ordered_receipts_sha256=receipts))
    real = controls['reference']
    labels = groups(rows)
    contrasts = {name:paired_estimates(candidate, controls[arm], real, labels)
                 for name, arm in [('original', 'original'), ('prior_shrink', 'ordinary_last_step')]}
    scores = {name:stats['full']['original'] for name,stats in contrasts.items()}
    scores['ordinary_last_step'] = fid_terms(candidate, real)
    record(OUT/'fid.json', dict(run=run,n=N,scores=scores,contrasts=contrasts,controls_sha256=hashes,
           candidate_sha256=digest(feature_file), ordered_receipts_sha256=receipts), immutable=True)
    if not (OUT/'latency.json').exists():
        with patch.object(native, 'OUT', OUT):
            native.benchmark(ctrl, rows, run)
    latency = read(OUT/'latency.json')
    times = latency['median_seconds']
    if latency['run'] != run or latency['timed'] != 10 or latency['warmup'] != 3:
        raise ValueError('Mismatched deployment benchmark')
    for arm in ('original', 'ordinary_last_step'):
        samples = latency['samples'][arm]
        values = [v['seconds'] for v in samples]
        if ([v['id'] for v in samples] != [r['id'] for r in rows[3:13]] or not np.isfinite(values).all()
                or min(values) <= 0 or not np.isclose(np.median(values), times[arm], atol=1e-12, rtol=0)):
            raise ValueError(f'Invalid latency samples for {arm}')
    ratio = times['ordinary_last_step']/times['original']
    deltas = {k:v['full']['delta']['fid'] for k,v in contrasts.items()}
    record(OUT/'completion.json', dict(**evidence,run=run,status='measured',rendered=N,
           fid_sha256=digest(OUT/'fid.json'), latency_sha256=digest(OUT/'latency.json'),
           candidate_over_svd32_latency=ratio, ordinary_deltas=deltas,
           eligible_for_larger_final=all(d<0 for d in deltas.values()) and ratio<=1.05), immutable=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true', help='Register and verify on CPU')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows, previous = register()
        bindings = {p:digest(Path(__file__).with_name(p)) for p in previous['code']}
        if bindings != previous['code']:
            raise ValueError('Reused control, deployed up, or inference source changed')
        record(OUT/'implementation.json', dict(driver_sha256=digest(Path(__file__)), dependencies=bindings,
               scorer_sha256=digest(ROOT/'scripts/search_fid_features.py'),
               preregistration_sha256=digest(OUT/'preregistration.json')), immutable=True)
        if not args.prepare:
            execute(rows, previous)
