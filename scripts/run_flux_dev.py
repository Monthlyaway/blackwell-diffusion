"""Encode, generate or time FLUX.1-dev with dev-specific guidance and text length."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch

from atomic_metadata import atomic_write_text
from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import load_manifest
from blackwell_quant.research import flux_dev
from single_image_io import atomic_save_png, SingleImageTimings


def write_json(path, content):
    atomic_write_text(path, json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def sample(pipe, row, args):
    torch.cuda.synchronize()
    started = time.perf_counter()
    image = flux_dev.generate_one(pipe, row, steps=args.steps, resolution=args.resolution)
    torch.cuda.synchronize()
    return image, time.perf_counter() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['encode', 'generate', 'benchmark'])
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--kind', choices=['bf16', 'native'])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--offset', type=int, default=0)
    parser.add_argument('--steps', type=int, default=flux_dev.STEPS)
    parser.add_argument('--resolution', type=int, default=1024)
    args = parser.parse_args()
    if args.offset < 0 or (args.limit is not None and args.limit < 1):
        parser.error('offset must be nonnegative and limit must be positive')
    torch.set_num_threads(8)
    rows = load_manifest(args.manifest)[args.offset:]
    if args.limit is not None:
        rows = rows[:args.limit]
    if not rows:
        parser.error('No selected rows')
    if torch.cuda.get_device_capability() != (12, 0) or '5090' not in torch.cuda.get_device_name():
        raise RuntimeError('Require the target RTX 5090 SM120 GPU')
    if args.action == 'encode':
        if args.output or args.kind:
            parser.error('encode uses a shared dev embedding cache; omit --kind and --output')
        exclusive()
        flux_dev.encode_rows(rows)
        return
    if not args.kind or not args.output:
        parser.error('generate and benchmark need --kind and --output')
    proof = flux_dev.provenance(args.kind)
    config = dict(model='flux_dev', execution_kind=args.kind, denoising_steps=args.steps,
                  resolution=args.resolution, guidance_scale=flux_dev.GUIDANCE, max_sequence_length=flux_dev.MAX_LENGTH,
                  execution_system='nunchaku_fused_flux_dev_v2' if args.kind == 'native' else 'diffusers_flux_dev',
                  action=args.action, sample_count=len(rows), generation_batch_size=1, torch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name(), torch_cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                  manifest=str(args.manifest.resolve()), manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                  offset=args.offset, limit=args.limit,
                  runtime_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in (Path(flux_dev.__file__), Path(__file__))},
                  timing_scope='single image cached embeddings load/transfer + denoising + VAE + PIL; excludes loading, encoding, PNG save',
                  **proof)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / 'config.json'
    if config_path.exists():
        if json.loads(config_path.read_text()) != config or load_manifest(out / 'manifest.json') != rows:
            raise ValueError('Existing dev output/manifest differs; choose a fresh output')
    elif any(out.iterdir()) and not (set(p.name for p in out.iterdir()) == {'manifest.json'} and load_manifest(out / 'manifest.json') == rows):
        raise ValueError('Output contains files without matching provenance')
    write_json(out / 'manifest.json', rows)
    write_json(config_path, config)
    exclusive()
    pipe = flux_dev.load_pipeline(args.kind)
    if args.action == 'benchmark':
        for i in range(3):
            flux_dev.generate_one(pipe, rows[i % len(rows)], steps=args.steps, resolution=args.resolution)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        samples = []
        for i in range(10):
            exclusive()
            row = rows[i % len(rows)]
            image, seconds = sample(pipe, row, args)
            del image
            samples.append(dict(filename=row['filename'], seed=row['seed'], seconds=seconds))
        result = dict(source_config=config, warmup_calls=3, measured_calls=10, samples=samples,
                      median_seconds=statistics.median(s['seconds'] for s in samples),
                      peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                      peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30)
        write_json(out / 'benchmark.json', result)
        print('BENCHMARK', args.kind, result['median_seconds'], flush=True)
        return
    images = out / 'images'
    images.mkdir(exist_ok=True)
    timings = SingleImageTimings(out / 'samples.jsonl')
    torch.cuda.reset_peak_memory_stats()
    generated = 0
    for index, row in enumerate(rows):
        destination = images / (row['filename'] + '.png')
        if timings.complete(row, destination):
            continue
        image, seconds = sample(pipe, row, args)
        atomic_save_png(image, destination)
        timings.record(dict(filename=row['filename'], seed=row['seed'], seconds=seconds,
                            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                            warmup=generated == 0, includes_capture_hooks=False))
        generated += 1
        print('GENERATED', args.kind, index + 1, '/', len(rows), seconds, flush=True)


if __name__ == '__main__':
    main()
