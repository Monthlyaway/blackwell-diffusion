"""Download and verify the pinned official Nunchaku NVFP4 rank32 FLUX.1-dev."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open

from atomic_metadata import atomic_write_text
from download_parallel import fetch_file

REPO = 'nunchaku-tech/nunchaku-flux.1-dev'
REVISION = '1a3d3f78b545e33a0897da2101150292ebbd158a'
FILE = 'svdq-fp4_r32-flux.1-dev.safetensors'
SIZE = 7038706888
SHA256 = '47188bd6b236c72203ac43219d5ee285baf699d06877fc4ecec217631a57cb2f'
DEST = Path(__file__).resolve().parents[1] / 'artifacts/models/flux_dev_native'


def check_runtime_layout(handle, config):
    from nunchaku import NunchakuFluxTransformer2DModelV2
    from nunchaku.models.linear import SVDQW4A4Linear
    from nunchaku.models.transformers.transformer_flux_v2 import convert_flux_state_dict
    types = {'BF16': torch.bfloat16, 'I32': torch.int32, 'I8': torch.int8, 'F8_E4M3': torch.float8_e4m3fn}
    with torch.device('meta'):
        model = NunchakuFluxTransformer2DModelV2.from_config(config).bfloat16()
        model._patch_model(precision='nvfp4', rank=32)
        state = model.state_dict()
        tensors = {key: torch.empty(handle.get_slice(key).get_shape(), dtype=types[handle.get_slice(key).get_dtype()])
                   for key in handle.keys()}
        converted = convert_flux_state_dict(tensors)
        missing = set(state) - set(converted)
        extra = set(converted) - set(state)
        # V2 supplies absent wcscales with ones and extracts wtscale as a module scalar.
        if any(not key.endswith('.wcscales') for key in missing) or any(not key.endswith('.wtscale') for key in extra):
            raise ValueError('Unexpected key mapping to the installed Nunchaku V2 runtime')
        for key in state.keys() & converted.keys():
            if state[key].shape != converted[key].shape or state[key].dtype != converted[key].dtype:
                raise ValueError(f'Unexpected packed checkpoint shape/dtype: {key}')
        layers = [layer for layer in model.modules() if isinstance(layer, SVDQW4A4Linear)]
        if len(layers) != 304 or any(layer.rank != 32 or layer.precision != 'nvfp4' for layer in layers):
            raise ValueError('Unexpected dev runtime packed layout')
    return dict(runtime_nvfp4_groups=len(layers), missing_default_channel_scales=len(missing),
                extracted_scalar_scales=len(extra), cpu_meta_layout_verified=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if not args.verify_only:
        fetch_file(REPO, REVISION, FILE, SIZE, SHA256, DEST, workers=args.workers)
    path = DEST / FILE
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != SHA256 or path.stat().st_size != SIZE:
        raise ValueError('Native FLUX.1-dev checkpoint differs from pinned LFS object')
    with safe_open(path, framework='pt', device='cpu') as handle:
        metadata = handle.metadata()
        qkeys = [key for key in handle.keys() if key.endswith('.qweight')]
        if not qkeys or not json.loads(metadata['config'])['guidance_embeds']:
            raise ValueError('Native file does not describe guidance-distilled FLUX.1-dev')
        config = json.loads(metadata['quantization_config'])
        if any(config[branch]['dtype'] != 'fp4_e2m1_all' or config[branch]['group_size'] != 16
               for branch in ('weight', 'activation')):
            raise ValueError('Unexpected weight/activation NVFP4 format')
        up = [key for key in handle.keys() if key.endswith('.lora_up')]
        if not up or any(handle.get_slice(key).get_shape()[-1] != 32 for key in up):
            raise ValueError('Unexpected native low-rank factors')
        layout = check_runtime_layout(handle, json.loads(metadata['config']))
    report = dict(repo=REPO, revision=REVISION, file=FILE, bytes=SIZE, sha256=digest,
                  qweight_tensors=len(qkeys), rank32_up_tensors=len(up), metadata=metadata,
                  mtime_ns=path.stat().st_mtime_ns, verified=True, **layout)
    atomic_write_text(DEST / 'verified.json', json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
