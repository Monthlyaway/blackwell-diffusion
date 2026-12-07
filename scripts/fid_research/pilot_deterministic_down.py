"""Measure frozen SANA gains, repeat noise, FID and latency with deterministic down-projection.

All gain values are frozen from the historical search before this pilot. Each
repeat generates the entire matched panel anew. The default panel is a subset
of the historical confirmation data, disjoint from the prompts that fit gains.
Run with PYTHONPATH=src:scripts:vendor/deepcompressor from the repository root.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import statistics
import time
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import load_manifest
from blackwell_quant.runtime import ROOT, embedding_provenance, encoder_cache_key, generate_one
from search_fid_features import digest
from search_gains import Experiment, record

FIT = ROOT / 'results/sana/direct_fid_v1'
SOURCE = ROOT / 'results/sana/search1024/svd_iter_r32'
CONFIRM = ROOT / 'artifacts/data/search_confirm256.json'
TRAIN = ROOT / 'artifacts/data/search.json'
BASE = [1., 1.]


def inputs(args):
    fit = json.loads((FIT/'source.json').read_text())
    config = json.loads((SOURCE/'config.json').read_text())
    selected = json.loads((FIT/'selection.json').read_text())
    frozen_hash = digest(FIT/'selection.json')
    if (fit['config_sha256'] != digest(SOURCE/'config.json')
            or json.loads((FIT/'confirmation.json').read_text())['selection_sha256'] != frozen_hash
            or fit['generator_sha256'] != digest(Path(__file__).with_name('search_gains.py'))
            or config['encoder_provenance'] != embedding_provenance('sana')):
        raise ValueError('SANA frozen gain source or encoder changed')
    design = json.loads((FIT/'design.json').read_text())
    if (design['search_sha256'] != digest(TRAIN) or design['confirmation_sha256'] != digest(CONFIRM)
            or selected['objective'] != 'actual generated-image FID'):
        raise ValueError('Unexpected historical FID fit protocol')
    gains = selected['chosen']
    best = min(selected['realized_search'], key=lambda entry: entry['fid'])
    if gains != best['gains'] or len(gains) != 2 or not np.isfinite(gains).all():
        raise ValueError('Frozen gains do not match minimum realized search FID')
    rows = load_manifest(args.manifest)[args.offset:args.offset+args.count]
    if len(rows) != args.count or args.count < 2 or args.offset < 0:
        raise ValueError('A full selected panel of >=2 rows is required')
    train = load_manifest(TRAIN)[:design['train_count']]
    for key in ('id', 'filename', 'prompt'):
        normalize = lambda s: ' '.join(s.casefold().split())
        selected_keys = {normalize(r[key]) for r in rows}
        if len(selected_keys) != len(rows) or selected_keys & {normalize(r[key]) for r in train}:
            raise ValueError(f'Pilot duplicates or overlaps gain-search {key}')
    if any(r['source'] != 'MJHQ-30K' or not Path(r['reference_image']).is_file() for r in rows):
        raise ValueError('Missing real MJHQ image for pilot')
    encodings = [ROOT/'artifacts/embeddings/sana' / (encoder_cache_key(r) + '.pt') for r in rows]
    if any(not p.is_file() for p in encodings):
        raise ValueError('Encode the chosen SANA manifest/subset before launching the pilot')
    source_files = [Path(__file__), Path(__file__).with_name('search_gains.py'), ROOT/'scripts/search_fid_features.py',
                    ROOT/'scripts/single_image_io.py', ROOT/'src/blackwell_quant/evaluation.py']
    controller = ROOT/'src/blackwell_quant/research/deterministic_down.py'
    if 'deterministic' in args.backends:
        if controller.exists():
            source_files.append(controller)
        elif not args.dry_run:
            raise FileNotFoundError(controller)
    plan = dict(source_config_sha256=fit['config_sha256'], historical_selection_sha256=frozen_hash,
                state_fingerprint=fit['state_fingerprint'], gains={'svd':BASE, 'chosen':gains}, resolution=fit['resolution'],
                denoising_steps=fit['steps'], generation_batch=1, backends=args.backends, repeats=2, offset=args.offset,
                count=len(rows), manifest=str(args.manifest.resolve()), manifest_sha256=digest(args.manifest),
                previously_used_confirmation_rows=len({r['id'] for r in load_manifest(CONFIRM)} & {r['id'] for r in rows}),
                reference_sha256=[digest(Path(r['reference_image'])) for r in rows], embedding_sha256=[digest(p) for p in encodings],
                labels='frozen search gains; independent of fitting; exploratory small-sample real MJHQ FID per repeat',
                timing=dict(warmup_per_configuration=args.warmup, measured_per_configuration=args.measurements,
                            scope='cached embeddings, diffusion, VAE, PIL; excl. gain setup, compile, PNG save and FID'),
                code_sha256={str(p.resolve().relative_to(ROOT)):digest(p) for p in source_files},
                tf32_generation={'cudnn':torch.backends.cudnn.allow_tf32, 'matmul':torch.backends.cuda.matmul.allow_tf32},
                packages={p:version(p) for p in ('torch','triton','diffusers','nunchaku','clean-fid','pillow','numpy','scipy')})
    return rows, plan


def image_dir(output, backend, rep, gains):
    return output / backend / f'repeat{rep}' / ('a%.6f_f%.6f' % tuple(gains)) / 'images'


def repeat_pixels(rows, first, second):
    samples = []
    total_squared, count = 0., 0
    for row in rows:
        arrays = []
        hashes = []
        for folder in (first, second):
            with Image.open(folder/(row['filename'] + '.png')) as image:
                a = np.asarray(image.convert('RGB'))
            arrays.append(a)
            hashes.append(hashlib.sha256(a.tobytes()).hexdigest())
        if arrays[0].shape != arrays[1].shape:
            raise ValueError('Unmatched RGB image dimensions')
        diff = np.subtract(*arrays, dtype=np.float32)
        squared = float(np.square(diff).sum(dtype=np.float64))
        total_squared += squared
        count += diff.size
        samples.append(dict(id=row['id'], seed=row['seed'], shape=list(diff.shape), rgb_sha256=hashes,
                            exact_pixels=hashes[0]==hashes[1], rmse_rgb_0_255=(squared/diff.size)**.5))
    return dict(exact_pixel_pairs=sum(r['exact_pixels'] for r in samples), count=len(samples),
                pooled_rmse_rgb_0_255=(total_squared/count)**.5, samples=samples)


def benchmark(exp, options, context, rows, args):
    samples = {backend:{key:[] for key in options} for backend in args.backends}
    for i in range(args.warmup+args.measurements):
        row = rows[i % len(rows)]
        backends = args.backends if i%2==0 else args.backends[::-1]
        for backend in backends:
            with context(backend):
                names = list(options) if i%4 in (0,3) else list(reversed(options))
                for key in names:
                    exclusive()
                    exp.set_gains(options[key])
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    image = generate_one(exp.pipe, 'sana', row, exp.resolution, exp.steps)
                    torch.cuda.synchronize()
                    seconds = time.perf_counter()-start
                    if i >= args.warmup:
                        samples[backend][key].append(dict(id=row['id'], seed=row['seed'], seconds=seconds))
                    del image
    report = {}
    for backend, timings in samples.items():
        report[backend] = {name:dict(samples=v, median_seconds=statistics.median(x['seconds'] for x in v))
                           for name,v in timings.items()}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=CONFIRM)
    parser.add_argument('--count', type=int, default=16)
    parser.add_argument('--offset', type=int, default=0)
    parser.add_argument('--backends', choices=('native','deterministic'), nargs='+', default=['native','deterministic'])
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--measurements', type=int, default=10)
    parser.add_argument('--output', type=Path, default=ROOT/'results/sana/deterministic_down_pilot16')
    parser.add_argument('--dry-run', action='store_true', help='Validate frozen selection, data and cached text on CPU')
    args = parser.parse_args()
    if args.warmup < 1 or args.measurements < 1 or len(set(args.backends)) != len(args.backends):
        parser.error('At least one warmup and measurement, with distinct backends, are required')
    torch.set_num_threads(4)
    rows, plan = inputs(args)
    if args.dry_run:
        print('Valid frozen pilot:', plan['gains'], len(rows), 'matched prompt/seed pairs per condition/repeat', flush=True)
        return
    exclusive()
    if torch.cuda.get_device_capability() != (12,0) or '5090' not in torch.cuda.get_device_name():
        raise RuntimeError('Pilot requires the target RTX 5090')
    plan['gpu'] = torch.cuda.get_device_name()
    record(args.output/'design.json', plan, immutable=True)
    record(args.output/'manifest.json', rows, immutable=True)
    exp = Experiment('sana', args.output, SOURCE)
    if len(exp.layers) != 200 or digest(args.output/'source.json') != digest(FIT/'source.json'):
        raise RuntimeError('Pilot does not match the original source/gain groups')
    controller = None
    if 'deterministic' in args.backends:
        from blackwell_quant.research.deterministic_down import DeterministicDown
        controller = DeterministicDown(exp.pipe.transformer)
        record(args.output/'layout_validation.json', controller.validation)
    def context(backend):
        return controller.enabled() if backend == 'deterministic' else nullcontext()
    original = exp.evaluator.fid_features
    def ieee_features(paths):
        matmul, cudnn = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
            return original(paths)
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = matmul, cudnn
    scores = {backend:{} for backend in args.backends}
    options = plan['gains']
    with patch.object(exp.evaluator,'fid_features',ieee_features):
        real = exp.real('reference', rows)
        for rep in (1,2):
            for backend in (args.backends if rep==1 else args.backends[::-1]):
                with context(backend):
                    condition = {}
                    for key in (list(options) if rep==1 else list(reversed(options))):
                        _, condition[key] = exp.run(f'{backend}/repeat{rep}', rows, options[key], real)
                    scores[backend][f'repeat{rep}'] = condition
    drift = {}
    deltas = {}
    for backend in args.backends:
        drift[backend] = {key:repeat_pixels(rows, image_dir(args.output,backend,1,g), image_dir(args.output,backend,2,g))
                          for key,g in options.items()}
        deltas[backend] = {repeat:s['chosen']['fid'] - s['svd']['fid'] for repeat,s in scores[backend].items()}
    comparison = {key: [scores['deterministic'][f'repeat{i}'][key]['fid']-scores['native'][f'repeat{i}'][key]['fid'] for i in (1,2)]
                  for key in options} if set(args.backends)=={'native','deterministic'} else {}
    summary = dict(scores=scores, chosen_minus_svd_fid=deltas, deterministic_minus_native_fid=comparison,
                   repeat_pixels=drift, design_sha256=digest(args.output/'design.json'))
    record(args.output/'quality.json',summary)
    latency = benchmark(exp, options, context, rows, args)
    record(args.output/'latency.json',latency)
    print('FID chosen minus SVD:', deltas, flush=True)
    print('Exact repeated images:', {b:{k:v['exact_pixel_pairs'] for k,v in d.items()} for b,d in drift.items()}, flush=True)
    print('Median seconds:', {b:{k:v['median_seconds'] for k,v in d.items()} for b,d in latency.items()}, flush=True)


if __name__ == '__main__':
    main()
