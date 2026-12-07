"""Optimize fused FLUX native rank32 factors exclusively by realized terminal-image FID.

Use PYTHONPATH=src:scripts:vendor/deepcompressor. Both the candidate and all
controls generate the same prompt/seed set within a split. The second split is
read for candidate evaluation only after the gains and search traces are frozen.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import statistics
import time

import torch

from atomic_metadata import atomic_write_text
from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import DEFAULT_ASSETS, ImageEvaluator, load_manifest
from blackwell_quant.flux_fused import flux_group_specs, install_flux_groups
from blackwell_quant.research import flux_dev
from blackwell_quant.runtime import ROOT, embedding_provenance, encode_manifest, generate_one, load_pipeline
from run_experiments import state_fingerprint
from search_fid_features import cache_features, digest, fid_terms
from single_image_io import atomic_save_png, SingleImageTimings

SCHNELL = ROOT / 'results/flux/search1024/official_native_v2/config.json'
BASE = (1., 1.)


def save(path, content, *, immutable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if immutable and path.exists() and json.loads(path.read_text()) != content:
        raise ValueError(f'Experiment identity differs at {path}; use a fresh output')
    atomic_write_text(path, json.dumps(content, indent=2, allow_nan=False, ensure_ascii=False) + '\n')


def split_rows(train_path, train_count, confirm_path, confirm_count):
    splits = []
    for path, n in ((train_path, train_count), (confirm_path, confirm_count)):
        rows = load_manifest(path)[:n]
        if len(rows) != n or n < 4:
            raise ValueError(f'Expected exactly {n} rows with n >= 4 in {path}')
        # Existing confirmation manifests also carry the search split label.
        if any(r['source'] != 'MJHQ-30K' or r['split'] not in {'search', 'confirm'} or
               not Path(r['reference_image']).is_file() for r in rows):
            raise ValueError('Need MJHQ search/confirmation rows with real reference images')
        splits.append(rows)
    for key in ('id', 'filename', 'prompt'):
        fields = [{(' '.join(r[key].casefold().split()) if key == 'prompt' else r[key]) for r in rows} for rows in splits]
        if any(len(field) != len(rows) for field, rows in zip(fields, splits)) or fields[0] & fields[1]:
            raise ValueError(f'Duplicate/cross-split {key}')
    return splits


def source_metadata(model, custom_path):
    if model == 'dev':
        proof = flux_dev.provenance('native')
        checkpoint = flux_dev.NATIVE_FILE
    else:
        cfg = json.loads(SCHNELL.read_text())
        checkpoint = ROOT / cfg['native_checkpoint']
        if cfg['model'] != 'flux' or cfg['execution_system'] != 'nunchaku_fused_flux' or digest(checkpoint) != cfg['native_checkpoint_sha256']:
            raise ValueError('Official schnell checkpoint differs from its registered run')
        if cfg['encoder_provenance'] != embedding_provenance('flux'):
            raise ValueError('FLUX.1-schnell encoder provenance changed')
        proof = dict(native_checkpoint_sha256=cfg['native_checkpoint_sha256'], official_source_sha256=digest(SCHNELL),
                     encoder_provenance=cfg['encoder_provenance'])
        for name, sha in cfg['runtime_sha256'].items():
            if digest(ROOT / 'src/blackwell_quant' / name) != sha:
                raise ValueError(f'Changed registered schnell runtime {name}')
    info = dict(official=proof, checkpoint_path=str(checkpoint), custom=None)
    if custom_path:
        cfg = json.loads(custom_path.read_text())
        label = 'flux_dev' if model == 'dev' else 'flux'
        if (cfg.get('model') != label or cfg.get('execution_kind') != 'native'
                or cfg.get('native_checkpoint_sha256') != proof['native_checkpoint_sha256']
                or cfg.get('encoder_provenance') != proof['encoder_provenance']):
            raise ValueError('Custom source must be a native run from this same FLUX checkpoint/encoder')
        states = ROOT / cfg['state_dir']
        groups = ROOT / cfg['activation_groups']
        signature = state_fingerprint(states)
        if cfg.get('state_fingerprint') != signature:
            raise ValueError('Custom state fingerprint differs from source run')
        manifest = groups / 'manifest.json'
        archived = json.loads(manifest.read_text())
        names = [name for name, _, _ in flux_group_specs()]
        signatures = {}
        for name in names:
            stat = (groups / (name + '.pt')).stat()
            signatures[name] = {'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
            state = torch.load(states / (name + '.pt'), mmap=True, weights_only=True, map_location='cpu')
            if state.get('method') != 'svd_iter_r32' or state['up'].shape[1] != 32:
                raise ValueError(f'{name}: custom source lacks the expected rank32 iterative SVD factors')
        if archived.get('output_signatures') != signatures:
            raise ValueError('Prepared fused group files have changed')
        info['custom'] = dict(source_config=str(custom_path.resolve()), source_sha256=digest(custom_path),
                              states=str(states), groups=str(groups), state_fingerprint=signature,
                              groups_manifest_sha256=digest(manifest))
    return info


def native_groups(transformer):
    from nunchaku.models.linear import SVDQW4A4Linear
    actual = {n: v for n, v in transformer.named_modules() if isinstance(v, SVDQW4A4Linear)}
    if set(actual) != {name for name, _, _ in flux_group_specs()}:
        raise ValueError('Expected exactly the 304 Nunchaku V2 W4A4 groups')
    result = {}
    for name, module in actual.items():
        if module.rank != 32 or module.precision != 'nvfp4':
            raise ValueError(f'Unexpected rank/precision in {name}')
        if '.attn.' in name:
            family = 0
        elif any(part in name for part in ('.ff.', '.ff_context.', '.mlp_fc')):
            family = 1
        else:
            raise ValueError(f'Unclassified native group {name}')
        result[name] = (family, module.proj_up, module.proj_up.detach().clone())
    if sum(v[0] == 0 for v in result.values()) != 152:
        raise ValueError('Expected 152 attention and 152 feed-forward rank32 groups')
    return result


@contextmanager
def scoring_precision():
    matmul, cudnn = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = matmul, cudnn


class Campaign:
    def __init__(self, args, design, info, control):
        self.args, self.design, self.control = args, design, control
        if args.model == 'dev':
            self.pipe = flux_dev.load_pipeline('native')
        else:
            self.pipe = load_pipeline('flux', native_checkpoint=info['checkpoint_path'])
        if control == 'custom':
            custom = info['custom']
            install_flux_groups(self.pipe.transformer, custom['states'], custom['groups'])
        self.layers = native_groups(self.pipe.transformer)
        self.evaluator = ImageEvaluator(device='cuda', batch_size=8)
        save(args.output / control / 'group_map.json', {n: v[0] for n,v in self.layers.items()}, immutable=True)

    @torch.no_grad()
    def apply(self, gains):
        for family, target, baseline in self.layers.values():
            target.copy_((baseline.float() * gains[family]).to(target.dtype))

    def image(self, row):
        if self.args.model == 'dev':
            return flux_dev.generate_one(self.pipe, row, resolution=self.design['resolution'], steps=self.design['steps'])
        return generate_one(self.pipe, 'flux', row, self.design['resolution'], self.design['steps'])

    def score(self, split, rows, gains):
        directory = self.args.output / self.control / split / ('a%.9f_f%.9f' % tuple(gains))
        images = directory / 'images'
        if (not (directory/'config.json').exists() or not (directory/'manifest.json').exists()) and (
                (directory/'samples.jsonl').exists() or (images.exists() and any(images.iterdir()))):
            raise ValueError(f'Existing generated data lack provenance at {directory}')
        images.mkdir(parents=True, exist_ok=True)
        config = dict(model='flux_dev' if self.args.model == 'dev' else 'flux', execution_kind='native',
                      execution_system='nunchaku_fused_flux_v2', denoising_steps=self.design['steps'],
                      encoder_provenance=self.design['source']['official']['encoder_provenance'],
                      generation_batch_size=1, resolution=self.design['resolution'], guidance=self.design['guidance'],
                      max_sequence_length=self.design['text_length'], gains=list(gains), control=self.control,
                      design_sha256=digest(self.args.output/'design.json'), sample_count=len(rows))
        save(directory/'config.json', config, immutable=True)
        save(directory/'manifest.json', rows, immutable=True)
        self.apply(gains)
        timings = SingleImageTimings(directory/'samples.jsonl')
        for index, row in enumerate(rows):
            path = images / (row['filename']+'.png')
            if timings.complete(row, path):
                continue
            torch.cuda.synchronize()
            started = time.perf_counter()
            image = self.image(row)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            atomic_save_png(image, path)
            timings.record(dict(filename=row['filename'], seed=row['seed'], seconds=seconds, includes_capture_hooks=False))
            if index % 16 == 0:
                print(self.control, split, gains, index+1, '/', len(rows), flush=True)
        with scoring_precision():
            policy = self.design['feature_policy']
            real = cache_features(self.args.output / split / 'real.npz', self.evaluator, rows,
                                  [Path(r['reference_image']) for r in rows], policy, {'source':'real MJHQ'})
            generated = cache_features(directory/'features.npz', self.evaluator, rows,
                                       [images/(r['filename']+'.png') for r in rows], policy,
                                       {'config_sha256':digest(directory/'config.json')})
        terms = fid_terms(generated, real)
        score = dict(**terms, count=len(rows), gains=list(gains), control=self.control,
                     features_sha256=digest(directory/'features.npz'), ref_features_sha256=digest(self.args.output/split/'real.npz'))
        save(directory/'fid.json', score)
        print('FID', self.control, split, gains, score['count'], score['fid'], flush=True)
        return score

    def benchmark(self, rows, chosen):
        groups = {'baseline': BASE}
        if tuple(chosen) != BASE:
            groups['chosen'] = chosen
        samples = {key: [] for key in groups}
        for i in range(13):
            order = list(groups) if i % 2 == 0 else list(reversed(groups))
            for key in order:
                exclusive()
                self.apply(groups[key])
                torch.cuda.synchronize()
                row = rows[i % len(rows)]
                started = time.perf_counter()
                image = self.image(row)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - started
                del image
                if i >= 3:
                    samples[key].append(dict(filename=row['filename'], seed=row['seed'], seconds=seconds))
        return {k: dict(gains=list(groups[k]), median_seconds=statistics.median(row['seconds'] for row in v), samples=v,
                        warmup=3, repeats=10) for k,v in samples.items()}


def optimize(measure, rounds, step, freeze_round):
    """Every accepted parameter change is the minimum realized search FID, with ties retaining the incumbent."""
    cache = {}
    def run(point):
        if point not in cache:
            cache[point] = measure(point)
        return cache[point]
    current = BASE
    run(current)
    for iteration in range(rounds):
        radius = step / 2**iteration
        probes = [current]
        for coordinate in range(2):
            for sign in (-1, 1):
                point = list(current)
                point[coordinate] += sign * radius
                probes.append(tuple(point))
        scores = [run(point) for point in probes]
        chosen = min(range(len(scores)), key=lambda i: scores[i]['fid'])
        freeze_round(iteration, dict(iteration=iteration, radius=radius, incumbent=list(current),
                                     realized_search_scores=scores, selected=list(probes[chosen])))
        current = probes[chosen]
    return list(current), list(cache.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['schnell', 'dev'], required=True)
    parser.add_argument('--train-base', choices=['official', 'custom'], default='official')
    parser.add_argument('--custom-source', type=Path, help='Optional same-checkpoint SVD rank32 config.json; always include official')
    parser.add_argument('--search', type=Path, default=ROOT/'artifacts/data/search.json')
    parser.add_argument('--confirm', type=Path, default=ROOT/'artifacts/data/search_confirm256.json')
    parser.add_argument('--search-count', type=int, required=True)
    parser.add_argument('--confirm-count', type=int, required=True)
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--step', type=float, default=.0625)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.rounds <= 8 or not 1e-4 <= args.step <= .25:
        parser.error('Require 1–8 rounds and initial step size between .0001 and .25')
    if args.train_base == 'custom' and not args.custom_source:
        parser.error('--train-base custom requires a same-model --custom-source config.json')
    search, confirm = split_rows(args.search, args.search_count, args.confirm, args.confirm_count)
    info = source_metadata(args.model, args.custom_source)
    packages = {p: importlib.metadata.version(p) for p in ('torch','torchvision','diffusers','transformers','nunchaku',
                                                           'numpy','scipy','clean-fid','pillow','safetensors')}
    code = [Path(__file__), ROOT/'scripts/search_fid_features.py', ROOT/'scripts/single_image_io.py',
            ROOT/'scripts/atomic_metadata.py', ROOT/'src/blackwell_quant/research/flux_dev.py',
            *[ROOT/'src/blackwell_quant'/name for name in ('evaluation.py','runtime.py','native.py','flux_fused.py','artifacts.py')]]
    feature_policy = dict(mode='clean', batch_size=8, device='cuda', extractor_sha256=digest(DEFAULT_ASSETS/'inception-2015-12-05.pt'),
                          tf32=False, blas_thread_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS')},
                          objective='exact empirical 2048-D Gaussian Frechet distance (sample-space nuclear norm)', packages=packages)
    def manifest_record(path, rows):
        selected = json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()
        return dict(path=str(path.resolve()), sha256=digest(path), count=len(rows),
                    selected_rows_sha256=hashlib.sha256(selected).hexdigest(),
                    reference_image_sha256=[digest(Path(r['reference_image'])) for r in rows])
    base_dir = ROOT/'artifacts/models'/('flux_dev' if args.model == 'dev' else 'flux')
    design = dict(model=args.model, train_base=args.train_base, controls=['official','custom'] if args.custom_source else ['official'],
                  source=info, search=manifest_record(args.search, search), confirm=manifest_record(args.confirm, confirm),
                  steps=50 if args.model == 'dev' else 4, text_length=512 if args.model == 'dev' else 256,
                  guidance=3.5 if args.model == 'dev' else 0., resolution=1024, batch_size=1,
                  base_component_hashes={str(p.relative_to(base_dir)): digest(p) for sub in ('vae','scheduler')
                                         for p in sorted((base_dir/sub).glob('*')) if p.suffix in {'.json','.safetensors'}},
                  initial_step=args.step, rounds=args.rounds, update='minimum measured paired-seed terminal image FID over incumbent and four axis probes; radius halves each round',
                  parameterization='multiply preexisting packed BF16 proj_up in 152 attention and 152 feedforward groups; no new runtime operators',
                  package_versions=packages, feature_policy=feature_policy,
                  generator_tf32={'cudnn':torch.backends.cudnn.allow_tf32, 'matmul':torch.backends.cuda.matmul.allow_tf32},
                  source_sha256={str(p.relative_to(ROOT)):digest(p) for p in code},
                  confirmation_rule='evaluate frozen gains and all selected baseline controls once; no adaptation on confirmation FID')
    save(args.output/'design.json', design, immutable=True)
    if args.plan_only:
        print('VALIDATED', args.model, args.search_count, args.confirm_count, 'rows per configuration', flush=True)
        return
    exclusive()
    if torch.cuda.get_device_capability() != (12, 0) or '5090' not in torch.cuda.get_device_name():
        raise RuntimeError('Require the target RTX 5090 SM120 GPU')
    save(args.output/'device.json', dict(gpu=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
                                        torch_cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version()), immutable=True)
    torch.set_num_threads(4)
    if args.model == 'dev':
        flux_dev.encode_rows(search + confirm)
    else:
        encode_manifest('flux', search + confirm)
    exp = Campaign(args, design, info, args.train_base)
    def log(index, payload):
        save(args.output/'rounds'/f'{index}.json', payload, immutable=True)
    chosen, scores = optimize(lambda p: exp.score('search', search, p), args.rounds, args.step, log)
    save(args.output/'selection.json', dict(chosen=chosen, realized_search_scores=scores,
                                          design_sha256=digest(args.output/'design.json')), immutable=True)
    baseline = exp.score('confirm', confirm, BASE)
    candidate = baseline if tuple(chosen) == BASE else exp.score('confirm', confirm, chosen)
    controls = {args.train_base: baseline}
    latency = {args.train_base: exp.benchmark(search, chosen)}
    other_controls = [tag for tag in design['controls'] if tag != args.train_base]
    del exp
    gc.collect()
    torch.cuda.empty_cache()
    for tag in other_controls:
        exp = Campaign(args, design, info, tag)
        exp.score('search', search, BASE)
        controls[tag] = exp.score('confirm', confirm, BASE)
        latency[tag] = exp.benchmark(search, BASE)
        del exp
        gc.collect()
        torch.cuda.empty_cache()
    save(args.output/'confirmation.json', dict(chosen=candidate, controls=controls, count=len(confirm),
                                               delta_chosen_minus_control={tag:candidate['fid']-r['fid'] for tag,r in controls.items()},
                                               selection_sha256=digest(args.output/'selection.json')))
    save(args.output/'latency.json', dict(timing='synchronized batch1 cached embeddings + denoiser + VAE + PIL; exclude packing and PNG output',
                                          measurements=latency))


if __name__ == '__main__':
    main()
