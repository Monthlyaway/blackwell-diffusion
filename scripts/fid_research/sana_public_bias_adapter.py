"""Pack a static bias correction into the stock public SANA NVFP4 cross-attention projections."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch

from download_sana_public_nvfp4 import MODELDIR, ROOT, digest, verify
from flux_dev_packed_weight_audit import PACK, packed_vector
from verify_sana_public_nvfp4 import require


OUT = ROOT / 'results/sana/public_nvfp4_baseline_v1/bias_response'
DIRECTIONS = OUT / 'directions.safetensors'
BLOCKS = MODELDIR / 'transformer_blocks.safetensors'
KEYS = tuple(f'transformer_blocks.{i}.cross_attn.{projection}.bias'
             for i in range(20) for projection in ('q_linear', 'out_proj'))
WIDTH = 2240


def change_bias(original, direction, gain):
    """Modify valid logical channels and preserve the packed padding."""
    require(math.isfinite(gain), 'The bias gain must be finite')
    require(original.dtype == torch.bfloat16 and original.shape == (2304,) and
            direction.dtype == torch.float32 and direction.shape == (WIDTH,) and
            direction.isfinite().all().item(), 'Invalid SANA packed bias or logical delta')
    logical = packed_vector(original)
    require(logical.isfinite().all().item(), 'Invalid released bias')
    if gain == 0:
        return original.clone()
    active = (logical[:WIDTH].float() + gain * direction).bfloat16()
    require(active.isfinite().all().item(), 'The requested gain overflows BF16')
    merged = torch.cat([active, logical[WIDTH:]])
    packed = PACK.pack_scale(merged[:,None], -1).reshape_as(original).contiguous()
    require(torch.equal(packed_vector(packed).view(torch.uint8), merged.view(torch.uint8)), 'Bias repack changed bytes')
    return packed


def tensor_sha(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy()).hexdigest()


class BiasAdapter:
    """Store the released weights and direction once. Every gain starts from the same checkpoint."""
    def __init__(self, directions_sha256):
        verify(BLOCKS)
        require(digest(DIRECTIONS) == directions_sha256, 'Different response direction')
        self.direction = load_file(DIRECTIONS, device='cpu')
        require(set(self.direction) == set(KEYS), 'Expected exactly 20 query biases and 20 output biases')
        with safe_open(BLOCKS, framework='pt', device='cpu') as weights:
            self.original = {k:weights.get_tensor(k) for k in KEYS}

    def weights(self, gain, blocks=None):
        require(math.isfinite(gain), 'The bias gain must be finite')
        enabled = set(range(20)) if blocks is None else set(blocks)
        require(all(type(i) is int and 0 <= i < 20 for i in enabled), 'Invalid SANA block index')
        return {
            k: change_bias(self.original[k], self.direction[k], gain)
            if int(k.split('.')[1]) in enabled else self.original[k].clone()
            for k in KEYS
        }

    def install(self, native_block, gain, blocks=None):
        # ModuleWrapper::loadDict(partial=True) copies registered biases, skips every missing parameter
        # and synchronizes the device. No callback is installed in the diffusion forward path.
        native_block.m.loadDict(self.weights(gain, blocks), True)


def export(output, weights):
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.exists():
        with TemporaryDirectory(dir=output.parent) as folder:
            pending = Path(folder)/'bias.safetensors'
            save_file(weights,pending)
            # Link a complete file without replacing a racing export.
            try:
                output.hardlink_to(pending)
            except FileExistsError:
                pass
    saved = load_file(output, device='cpu')
    require(set(saved) == set(weights) and all(tensor_sha(saved[k]) == tensor_sha(weights[k])
            and saved[k].shape == weights[k].shape and saved[k].dtype == weights[k].dtype for k in KEYS),
            'Existing export contains different packed biases')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gain', type=float, required=True)
    parser.add_argument('--blocks', nargs='+', type=int, help='Zero-based block indices to modify (default: all 20)')
    parser.add_argument('--directions-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    adapter = BiasAdapter(args.directions_sha256)
    weights = adapter.weights(args.gain, args.blocks)
    export(args.output, weights)
    print(json.dumps(dict(gain=args.gain,sha256=digest(args.output),packed_bf16_tensors=len(weights),
                     changed_logical_elements=sum((packed_vector(weights[k])[:WIDTH] !=
                         packed_vector(adapter.original[k])[:WIDTH]).count_nonzero().item() for k in KEYS))))


if __name__=='__main__':
    main()
