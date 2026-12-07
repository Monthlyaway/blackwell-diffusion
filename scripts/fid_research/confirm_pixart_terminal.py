"""Confirm frozen PixArt terminal and scalar bias winners on the full registered search400 panel."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
from statistics import median
import time
from zipfile import ZipFile

import numpy as np
from safetensors import safe_open
import torch

from audit_next_round_data import lexical
from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import DEFAULT_ASSETS, ImageEvaluator, load_manifest
from blackwell_quant.runtime import ROOT, embedding_provenance, encoder_cache_key, generate_one, load_pipeline, replace_layers
from pixart_bias_search import score_precision
from pixart_terminal_gradient import ANCHOR, BANK, CONFIG, LAYER, STATE, load_tensors, pack_bias
from run_experiments import state_fingerprint
from search_fid_features import cache_features, digest, fid_terms
from search_gains import record
from single_image_io import SingleImageTimings, atomic_save_png

PANEL = ROOT / 'results/fid_protocol/search400.json'
DEFAULT_PILOT = ROOT / 'results/pixart/terminal_gradient_cpu_scorer'
DEFAULT_OUTPUT = ROOT / 'results/pixart/terminal_gradient_confirm400'
FF = [f'transformer_blocks.{i}.ff.net.2' for i in range(28)]


def read(path):
    return json.loads(path.read_text())


def object_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def panel_and_source():
    protocol = read(PANEL.parent / 'protocol.json')['panels']
    rows = load_manifest(PANEL)
    anchor = load_manifest(ANCHOR)
    if (protocol['search400'] != {'n': 400, 'sha256': digest(PANEL)}
            or protocol['anchor1000'] != {'n': 1000, 'sha256': digest(ANCHOR)}
            or len(rows) != 400 or len({r['id'] for r in rows}) != 400
            or len({lexical(r['prompt']) for r in rows}) != 400
            or len(Counter(r['category'] for r in rows)) != 10
            or set(Counter(r['category'] for r in rows).values()) != {40}
            or {r['id'] for r in rows} & {r['id'] for r in anchor}
            or {lexical(r['prompt']) for r in rows} & {lexical(r['prompt']) for r in anchor}
            or any(r['split'] != 'search400' for r in rows)):
        raise ValueError('Unregistered, incomplete, or overlapping search400')
    source = read(CONFIG)
    if (source['model'] != 'pixart' or source['execution_kind'] != 'native' or source['backend'] != 'native'
            or source['batch_size'] != 1 or source['denoising_steps'] != 20 or source['resolution'] != 1024
            or source['torch'] != str(torch.__version__) or source['diffusers'] != version('diffusers')
            or source['encoder_provenance'] != embedding_provenance('pixart')
            or source['state_fingerprint'] != state_fingerprint(STATE)
            or any(digest(ROOT / 'src/blackwell_quant' / k) != v for k, v in source['runtime_sha256'].items())):
        raise ValueError('Frozen 1024², 20-step, batch-1 native SVD32 parent changed')
    archive = read(ROOT / 'artifacts/data/image_assets.json')['files'][0]
    if digest(Path(archive['path'])) != archive['sha256']:
        raise ValueError('MJHQ source ZIP changed')
    with ZipFile(archive['path']) as z:
        for row in rows:
            path = Path(row['reference_image'])
            if path.read_bytes() != z.read(row['category'] + '/' + row['filename'] + '.jpg'):
                raise ValueError(f'MJHQ reference differs from archived JPEG: {path}')
    embeddings = [digest(ROOT / 'artifacts/embeddings/pixart' / (encoder_cache_key(r) + '.pt')) for r in rows]
    return rows, source, {'panel_sha256': digest(PANEL), 'source_sha256': digest(CONFIG),
                          'reference_zip_sha256': archive['sha256'], 'embedding_hashes_sha256': object_hash(embeddings)}


def original_biases():
    path = ROOT / 'artifacts/models/pixart/transformer/diffusion_pytorch_model.safetensors'
    with safe_open(path, framework='pt', device='cpu') as weights:
        return {name: weights.get_tensor(name + '.bias').bfloat16() for name in FF}


def check_selection(path, field, score_field, metric):
    data = read(path)
    scores = {float(k): float(v[metric]['fid'] if isinstance(v[metric], dict) else v[metric])
              for k, v in data[score_field].items()}
    if not scores or not all(math.isfinite(x) for x in scores.values()) or data[field] != min(scores, key=scores.get):
        raise ValueError(f'Frozen winner disagrees with selection scores: {path}')
    return data


def frozen_biases(pilot, scalar, include_scalar):
    original = original_biases()
    base = {k: pack_bias(v) for k, v in original.items()}
    tp = pilot / 'selection.json'
    selection = check_selection(tp, 'winner_fraction', 'scores', 'mixed_fid1000')
    k = selection['winner_fraction']
    td = read(pilot / 'design.json')
    candidates = [0., *td['rms_fractions']]
    anchor_ids = {r['id'] for r in load_manifest(ANCHOR)}
    fit_rows = td['train_ids'] + td['eval_ids']
    if (td['source_sha256'] != digest(CONFIG) or td['layer'] != LAYER or td['anchor_manifest_sha256'] != digest(ANCHOR)
            or selection['run'] != digest(pilot / 'design.json') or selection['eval_count'] != len(td['eval_ids'])
            or len(set(fit_rows)) != len(fit_rows) or not set(fit_rows) <= anchor_ids
            or set(float(v) for v in selection['scores']) != set(candidates)):
        raise ValueError('Terminal selection is unregistered or references another run')
    path = Path(selection['checkpoint']['path'])
    if digest(path) != selection['checkpoint']['sha256']:
        raise ValueError('Frozen terminal checkpoint changed')
    item = load_tensors(path)
    if (item['fraction'] != k or item['layer'] != LAYER or item['run'] != selection['run']
            or item['packed_bias'].dtype != torch.bfloat16 or not torch.isfinite(item['logical_bias']).all()
            or item['logical_bias'].shape != original[LAYER].shape
            or not torch.equal(item['packed_bias'], pack_bias(item['logical_bias']))
            or (k == 0 and not torch.equal(base[LAYER], item['packed_bias']))):
        raise ValueError('Invalid terminal physical bias')
    configs = {'original': base, 'terminal': {**base, LAYER: item['packed_bias']}}
    sources = {'terminal_fraction': k, 'terminal_selection_sha256': digest(tp), 'terminal_checkpoint_sha256': digest(path)}
    execution_path = pilot / 'vjp_execution.json'
    execution = read(execution_path)
    if (execution['parent_design_sha256'] != selection['run'] or
            execution['repair_sha256'] != digest(Path(__file__).with_name('pixart_terminal_cpu_scorer.py'))):
        raise ValueError('Terminal VJP policy changed')
    sources['terminal_vjp_execution_sha256'] = digest(execution_path)
    sd = read(scalar / 'design.json')
    scalar_rows = sd['query_ids'] + sd['rerank_ids']
    if (len(set(scalar_rows)) != len(scalar_rows) or not set(scalar_rows) <= anchor_ids
            or sd['source_sha256'] != digest(CONFIG) or sd['reference_manifests']['anchor1000'] != digest(ANCHOR)
            or sd['reference_manifests']['search400'] != digest(PANEL)
            or sd['generator_sha256'] != digest(Path(__file__).with_name('pixart_bias_search.py'))):
        raise ValueError('Scalar experiment source or panel changed')
    dp = scalar / 'channel_directions.npz'
    sources.update(scalar_design_sha256=digest(scalar / 'design.json'), direction_sha256=digest(dp))
    if include_scalar:
        sp = scalar / 'selection.json'
        select = check_selection(sp, 'winner', 'rerank', 'mixed_fid1000')
        strength = float(select['winner'])
        if select['direction_sha256'] != sources['direction_sha256']:
            raise ValueError('Frozen scalar directions changed')
        with np.load(dp, allow_pickle=False) as directions:
            if set(directions.files) != set(base):
                raise ValueError('Incomplete scalar direction set')
            scalar_biases = {}
            for name, v in original.items():
                d = torch.from_numpy(directions[name])
                if d.shape != v.shape or not torch.isfinite(d).all():
                    raise ValueError(f'Invalid scalar direction at {name}')
                scalar_biases[name] = pack_bias((v.float() + strength * d).bfloat16())
        configs['scalar'] = scalar_biases
        sources.update(scalar_strength=strength, scalar_selection_sha256=digest(sp))
    return configs, sources


def identities(configs, state):
    roles, evidence = {}, {}
    for name, biases in configs.items():
        hashes = {k: hashlib.sha256(v.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                  for k, v in biases.items()}
        identity = object_hash({'shared_state_fingerprint': state, 'all_28_packed_bf16_biases': hashes})
        roles[name] = identity
        evidence[identity] = {'packed_sha256_by_layer': hashes, 'roles': [r for r, h in roles.items() if h == identity]}
    return roles, evidence


def selection_plan(previous, available, require_scalar):
    include = available if previous is None else 'scalar' in previous['roles']
    if require_scalar and not include:
        raise ValueError('The requested scalar comparison requires its frozen selection and a compatible output directory')
    return include


def policy():
    return {'device': 'cuda', 'mode': 'clean', 'tf32': False, 'batch_size': 8, 'torch': str(torch.__version__),
            'weights': digest(DEFAULT_ASSETS / 'inception-2015-12-05.pt'),
            'extractor_sha256': digest(ROOT / 'src/blackwell_quant/evaluation.py')}


def verified_bank(cache, rows, paths, expected):
    with np.load(cache, allow_pickle=False) as f:
        x = f['features']
        provenance = {**expected, 'image_hashes': [digest(p) for p in paths]}
        if (json.loads(str(f['provenance'])) != provenance or f['ids'].tolist() != [r['id'] for r in rows]
                or x.shape != (400, 2048) or x.dtype != np.float32 or not np.isfinite(x).all()):
            raise ValueError(f'Changed images, row order, features or scorer metadata: {cache}')
    return x


def archive_paths(scalar, roles, sources):
    folder = scalar / 'confirm'
    candidates = {'reference': folder / 'real.npz', roles['original']: folder / 'bias_+0.0000/features.npz'}
    if 'scalar' in roles and roles['scalar'] != roles['original']:
        candidates[roles['scalar']] = folder / f"bias_{sources['scalar_strength']:+.4f}" / 'features.npz'
    return candidates


def archive_features(cache, rows, scalar, p, sources, reference=False):
    if reference:
        return verified_bank(cache, rows, [Path(r['reference_image']) for r in rows], {**p, 'source': 'MJHQ'})
    folder = cache.parent
    config = read(folder / 'config.json')
    expected_strength = 0. if folder.name == 'bias_+0.0000' else sources['scalar_strength']
    if (load_manifest(folder / 'manifest.json') != rows or config != {'direction_sha256': sources['direction_sha256'],
            'strength': expected_strength, 'design_sha256': digest(scalar / 'design.json')}):
        raise ValueError(f'Archive does not correspond to the canonical scalar arm: {folder}')
    paths = [folder / 'images' / (r['filename'] + '.png') for r in rows]
    return verified_bank(cache, rows, paths, {**p, 'source': 'pixart native', 'config_sha256': digest(folder / 'config.json')})


def set_biases(pipe, biases):
    with torch.no_grad():
        for name, value in biases.items():
            pipe.transformer.get_submodule(name).native.bias.copy_(value)


def generated_bank(out, rows, identity, pipe, evaluator, p, source):
    folder = out / 'generated' / identity
    images = folder / 'images'
    images.mkdir(parents=True, exist_ok=True)
    record(folder / 'config.json', {'design_sha256': digest(out / 'design.json'), 'physical_sha256': identity}, immutable=True)
    record(folder / 'manifest.json', rows, immutable=True)
    paths = [images / (r['filename'] + '.png') for r in rows]
    samples = SingleImageTimings(folder / 'samples.jsonl')
    for i, (row, path) in enumerate(zip(rows, paths, strict=True)):
        if samples.complete(row, path):
            continue
        torch.cuda.synchronize()
        start = time.perf_counter()
        image = generate_one(pipe, 'pixart', row, source['resolution'], source['denoising_steps'])
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        atomic_save_png(image, path)
        samples.record({'filename': row['filename'], 'seed': row['seed'], 'seconds': elapsed, 'includes_capture_hooks': False})
        if (i + 1) % 50 == 0:
            print('CONFIRM', identity[:12], i + 1, '/', len(rows), flush=True)
    cache = folder / 'features.npz'
    with score_precision():
        x = cache_features(cache, evaluator, rows, paths, p, {'source': 'pixart native', 'config_sha256': digest(folder / 'config.json')})
    return cache, x


def timing_order(keys, i):
    # Each prompt is timed on every distinct physical configuration. Reverse
    # alternating rounds for two arms; use all six permutations for three.
    if len(keys) <= 2:
        return keys if i % 2 == 0 else keys[::-1]
    shift = i // 2 % len(keys)
    rotated = keys[shift:] + keys[:shift]
    return rotated if i % 2 == 0 else rotated[::-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pilot', type=Path, default=DEFAULT_PILOT)
    ap.add_argument('--scalar', type=Path, default=BANK)
    ap.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument('--require-scalar', action='store_true', help='Require the frozen scalar winner at first registration')
    ap.add_argument('--dry-run', action='store_true', help='Check CPU provenance, winners and physical aliases without generation')
    a = ap.parse_args()
    rows, src, provenance = panel_and_source()
    out = a.output
    previous = read(out / 'design.json') if (out / 'design.json').exists() else None
    include = selection_plan(previous, (a.scalar / 'selection.json').is_file(), a.require_scalar)
    configs, sources = frozen_biases(a.pilot, a.scalar, include)
    roles, evidence = identities(configs, src['state_fingerprint'])
    candidates = archive_paths(a.scalar, roles, sources)
    archives = ({k: {'path': str(v.resolve()), 'sha256': digest(v)} for k, v in candidates.items() if v.is_file()}
                if previous is None else previous['archives'])
    p = policy()
    matrices = {}
    for k, info in archives.items():
        path = Path(info['path'])
        if k not in candidates or path.resolve() != candidates[k].resolve() or digest(path) != info['sha256']:
            raise ValueError(f'Frozen archive identity changed: {path}')
        matrices[k] = archive_features(path, rows, a.scalar, p, sources, k == 'reference')
    design = {**provenance, **sources, 'script_sha256': digest(Path(__file__)), 'score_policy': p, 'count': 400,
              'roles': roles, 'physical_identity': evidence, 'shared_state_fingerprint': src['state_fingerprint'],
              'archives': archives, 'generation_tf32': {'matmul': torch.backends.cuda.matmul.allow_tf32,
                'cudnn': torch.backends.cudnn.allow_tf32}, 'timing': {'warmup': 3, 'timed': 10, 'rows': [r['id'] for r in rows[:13]],
                'scope': src['timing_scope'], 'order': 'round robin and reversed consecutive pairs'}}
    if previous is not None and previous != design:
        raise ValueError('Confirmation design changed on resume')
    if a.dry_run:
        print(json.dumps({'count': len(rows), 'roles': roles, 'distinct': len(evidence), 'archives': archives}, indent=2))
        return
    exclusive()
    if torch.cuda.get_device_name() != src['gpu']:
        raise ValueError(f"Expected native source GPU {src['gpu']}")
    record(out / 'design.json', design, immutable=True)
    torch.set_num_threads(4)
    pipe = load_pipeline('pixart')
    replace_layers(pipe.transformer, STATE, 'native')
    for name, value in configs['original'].items():
        layer = pipe.transformer.get_submodule(name)
        if layer.outer != 'unit' or layer.rank != 32 or not torch.equal(layer.native.bias.cpu(), value):
            raise ValueError(f'CPU packing disagrees with live original native layer {name}')
    evaluator = ImageEvaluator(device='cuda', batch_size=8)
    receipts = dict(archives)
    if 'reference' not in matrices:
        path = out / 'real.npz'
        with score_precision():
            matrices['reference'] = cache_features(path, evaluator, rows, [Path(r['reference_image']) for r in rows], p, {'source': 'MJHQ'})
        receipts['reference'] = {'path': str(path.resolve()), 'sha256': digest(path)}
    deployment = {key: {k: v.cuda() for k, v in configs[info['roles'][0]].items()} for key, info in evidence.items()}
    scores = {}
    for key, params in deployment.items():
        set_biases(pipe, params)
        if key not in matrices:
            path, matrices[key] = generated_bank(out, rows, key, pipe, evaluator, p, src)
            receipts[key] = {'path': str(path.resolve()), 'sha256': digest(path)}
        scores[key] = fid_terms(matrices[key], matrices['reference'])
        if not all(math.isfinite(v) for v in scores[key].values()):
            raise ValueError('Nonfinite 400-image FID')
    by_role = {role: scores[key]['fid'] for role, key in roles.items()}
    record(out / 'verification.json', {'design_sha256': digest(out / 'design.json'), 'n': len(rows), 'features': receipts,
           'fid_by_physical_config': scores, 'fid400': by_role, 'differences_vs_original': {k: v - by_role['original'] for k, v in by_role.items()},
           'both_winners_physically_original': roles['terminal'] == roles['original'] == roles.get('scalar'),
           'both_winners_selected_zero': sources['terminal_fraction'] == 0 and sources.get('scalar_strength') == 0}, immutable=True)
    # Repeating all latency rows after an interruption preserves the counterbalanced rounds in one exclusive window.
    keys = list(deployment)
    samples = {key: [] for key in keys}
    orders = []
    for i, row in enumerate(rows[:13]):
        order = timing_order(keys, i)
        orders.append(order)
        for key in order:
            set_biases(pipe, deployment[key])
            exclusive()
            torch.cuda.synchronize()
            start = time.perf_counter()
            generate_one(pipe, 'pixart', row, src['resolution'], src['denoising_steps'])
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise ValueError('Invalid latency sample')
            if i >= 3:
                samples[key].append(elapsed)
    results = {key: {'seconds': v, 'median_seconds': median(v)} for key, v in samples.items()}
    record(out / 'latency.json', {'verification_sha256': digest(out / 'verification.json'), 'design_sha256': digest(out / 'design.json'),
           'roles': roles, 'gpu': torch.cuda.get_device_name(), 'order_by_round': orders, 'batch_size': 1,
           'warmup': 3, 'timed': 10, 'scope': src['timing_scope'], 'physical_configurations': results,
           'median_seconds_by_role': {k: results[v]['median_seconds'] for k, v in roles.items()}})


if __name__ == '__main__':
    main()
