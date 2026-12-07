"""Measure timestep/CFG conditional output drift on archived real BF16 PixArt activations."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from torch.nn.functional import cosine_similarity

from atomic_metadata import atomic_write_text
from blackwell_quant.artifacts import expand_state
from blackwell_quant.evaluation import load_manifest
from blackwell_quant.quantizer import nvfp4
from blackwell_quant.runtime import ROOT


def capture_groups(record):
    info = record['token_info']
    calls, steps = info['calls'], info['steps']
    shapes = info['shapes']
    if (len(shapes) != 1 or len(shapes[0]) != 3 or shapes[0][0] != 2
            or info['sampling'] != 'uniform rows per full denoising call'):
        raise ValueError('Cannot identify fixed CFG branches in this capture')
    count, remainder = divmod(len(record['x']), calls)
    if remainder or calls % steps or count <= 1:
        raise ValueError('Unexpected capture row ordering')
    tokens = shapes[0][1]
    branch = torch.linspace(0, 2*tokens-1, count).long() // tokens
    return ((torch.arange(calls) % steps * 4 // steps)[:, None] * 2 + branch).reshape(-1)


def drift(record, state):
    groups = capture_groups(record)
    raw = record['x'].float()
    smooth = state['smooth'].bfloat16()
    down = (state['down'].bfloat16().double() / smooth.double()).bfloat16().float()
    quant_input = torch.cat([nvfp4((x / smooth.float()).bfloat16().float(), outer='unit', round_scale_first=False)
                             for x in raw.split(128)])
    teacher = raw @ record['weight'].float().T
    proxy = quant_input @ state['residual'].T + (raw @ down.T) @ state['up'].bfloat16().float().T
    means, stds = [], []
    for group in groups.unique():
        x, y = teacher[groups == group], proxy[groups == group]
        means.append(x.mean(0) - y.mean(0))
        stds.append(x.std(0, unbiased=False) - y.std(0, unbiased=False))
    mean, std = torch.stack(means), torch.stack(stds)
    metrics = dict(mean_gap_squared=float(mean.square().mean()), std_gap_squared=float(std.square().mean()),
                   paired_mse=float((teacher - proxy).square().mean()), samples_per_group=torch.bincount(groups).tolist())
    return mean, std, metrics


def main():
    torch.set_num_threads(3)
    root = ROOT / 'artifacts/calibration/pixart'
    results = []
    for depth in (0, 14, 27):
        for role in ('attn1.to_out.0', 'attn2.to_out.0', 'ff.net.2'):
            name = f'transformer_blocks.{depth}.{role}'
            source = root / 'svd_iter_r32' / (name+'.pt')
            state = expand_state(torch.load(source, mmap=True, map_location='cpu', weights_only=True))
            views, prompt_ids = [], []
            for subdir, expected in zip(('activations', 'heldout_activations'), state['source_signature'], strict=True):
                path = root / subdir / source.name
                stat = path.stat()
                if expected != {'path': str(path), 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}:
                    raise ValueError(f'Changed calibration input: {path}')
                record = torch.load(path, mmap=True, map_location='cpu', weights_only=True)
                meta = record['metadata']
                manifest = ROOT / meta['manifest']
                if meta['manifest_sha256'] != hashlib.sha256(manifest.read_bytes()).hexdigest():
                    raise ValueError('Capture manifest has changed')
                first = meta['offset']
                used = load_manifest(manifest)[first:first + meta['sample_count']]
                prompt_ids.append([r['filename'] for r in used])
                views.append(drift(record, state))
            if set(prompt_ids[0]) & set(prompt_ids[1]):
                raise ValueError('Overlapping capture prompts')
            train, val = views
            results.append(dict(layer=name, baseline_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                                train_ids=prompt_ids[0], heldout_ids=prompt_ids[1], train=train[2], heldout=val[2],
                                mean_gap_cos=float(cosine_similarity(train[0].flatten(), val[0].flatten(), dim=0)),
                                std_gap_cos=float(cosine_similarity(train[1].flatten(), val[1].flatten(), dim=0))))
    description = ('FP32 NVFP4 simulation using real BF16 model inputs and stored SVD32 residual/factors. '
                   'Binning reproduces four equal denoising phases x two CFG branches. '
                   'Metrics concern teacher-input layer outputs. This analysis fits no parameters and uses no images.')
    out = ROOT / 'results/pixart/svd32_conditional_output_drift.json'
    atomic_write_text(out, json.dumps(dict(description=description, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                           layers=results), indent=2) + '\n')
    print('Recorded', len(results), 'PixArt layer diagnostics', flush=True)


if __name__ == '__main__':
    main()
