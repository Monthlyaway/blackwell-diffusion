"""Distinguish archived PixArt checkpoints by native packed layer bytes and activation policies."""
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path

import torch

from blackwell_quant.artifacts import load_state
from blackwell_quant.native import build_native
from blackwell_quant.runtime import image_token_layer
from pixart_archive_screen_features import OUT, ROOT, digest, read, rel, require
from search_gains import record


def checkpoint(arm):
    config_path = ROOT / arm['config']
    require(digest(config_path) == arm['config_sha256'], 'Archived config changed')
    config = read(config_path)
    for name in ('native.py', 'runtime.py', 'artifacts.py', 'quantizer.py'):
        require(digest(ROOT / 'src/blackwell_quant' / name) == config['runtime_sha256'][name],
                f'Archived runtime differs for {name}')
    directory = (ROOT / config['state_dir']).resolve()
    key = sha256(str(directory).encode()).hexdigest()
    cache = read(ROOT / 'artifacts/fingerprints' / (key + '.json'))
    checksums = {name: item['sha256'] for name, item in cache.items()}
    signed = sha256(json.dumps(checksums, sort_keys=True).encode()).hexdigest()
    require(signed == arm['state_fingerprint'] == config['state_fingerprint'], 'Archived checkpoint differs')
    return directory, checksums


def raw_digest(tensor):
    tensor = tensor.detach().cpu().contiguous()
    return {'dtype': str(tensor.dtype), 'shape': list(tensor.shape),
            'sha256': sha256(tensor.reshape(-1).view(torch.uint8).numpy()).hexdigest()}


def signature(path, expected):
    require(digest(path) == expected, 'Different constituent layer bytes: ' + str(path))
    state = load_state(path)
    config = state.get('config', state.get('metadata', {}))
    outer = config.get('activation_outer', config.get('outer', 'unit'))
    group = int(config.get('token_group', 1))
    strength = float(config.get('spatial_strength', 4.0))
    spatial = config.get('spatial', config.get('spatial_rounding', False))
    image = image_token_layer(path.stem)
    params = {key: state.get(key) for key in ('residual', 'down', 'up', 'smooth', 'permutation', 'scales', 'global_scale')}
    module = build_native(**params, bias=None, outer=outer, token_group=group, spatial=spatial,
                          spatial_strength=strength, image_tokens=image)
    # Skip the common base bias and unused auxiliary buffers. Only include tensors
    # explicitly consumed in native forward, and normalize token/group synonyms.
    active = ('qweight', 'wscales', 'proj_down', 'proj_up', 'smooth_factor')
    packed = {key: raw_digest(getattr(module.native, key)) for key in active}
    packed['alpha'] = raw_digest(module.weight_global_scale)
    if outer != 'unit':
        packed['outer_smooth'] = raw_digest(module.smooth)
    if module.permutation is not None and not torch.equal(module.permutation, torch.arange(module.in_features)):
        packed['permutation'] = raw_digest(module.permutation)
    settings = {'outer': 'group' if outer in ('group', 'token') else outer,
                'token_group': group if outer in ('group', 'token') else None,
                'spatial_strength': strength if image and spatial and strength > 0 else 0.0}
    fingerprint = sha256(json.dumps([packed, settings], sort_keys=True).encode()).hexdigest()
    return dict(signature=fingerprint, activation=settings, tensors=packed, layer_sha256=expected)


def audit():
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Requires CPU-only mode')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    receipt = OUT / 'extraction.json'
    sources = {name: checkpoint(row) for name, row in read(receipt)['arms'].items() if name != 'bf16'}
    file_names = set(next(iter(sources.values()))[1])
    require(all(set(hashes) == file_names for _, hashes in sources.values()), 'Different target layer sets')
    priority = ('attn2.to_k', 'ff.net.2', 'attn1.to_q', 'attn2.to_v', 'attn1.to_out.0', 'ff.net.0.proj')
    preferred = [f'transformer_blocks.{block}.{suffix}.pt' for block in (0, 14, 27) for suffix in priority]
    order = [name for name in preferred if name in file_names] + sorted(file_names - set(preferred))
    groups = [sorted(sources)]
    rounds = {}
    for layer in order:
        if all(len(group) == 1 for group in groups):
            break
        layer_evidence, by_source, new = {}, {}, []
        for group in groups:
            if len(group) == 1:
                new.append(group)
                continue
            parts = defaultdict(list)
            for name in group:
                directory, hashes = sources[name]
                expected = hashes[layer]
                if expected not in by_source:
                    by_source[expected] = signature(directory / layer, expected)
                else:
                    require(digest(directory / layer) == expected, 'Changed duplicate layer file')
                layer_evidence[name] = by_source[expected]
                parts[by_source[expected]['signature']].append(name)
            new.extend(parts.values())
        groups = new
        rounds[layer] = layer_evidence
        print(layer, len(groups), 'distinct groups', flush=True)
    unresolved = [group for group in groups if len(group) > 1]
    report = dict(
        extraction=rel(receipt), extraction_sha256=digest(receipt), driver_sha256=digest(Path(__file__)),
        candidates=len(sources), layers_per_model=len(file_names), candidate_pairs=len(sources)*(len(sources)-1)//2,
        tested_layers=len(rounds), rounds=rounds, distinct_groups=len(groups), unresolved=unresolved,
        scope='CPU repack with archive-matched wrapper and layer SHA; a different packed tensor or active policy '
              'at one shared layer distinguishes a pair. This is a model identity check, not a forward-equivalence test.',
    )
    record(OUT / 'physical_identity.json', report, immutable=True)


if __name__ == '__main__':
    audit()
