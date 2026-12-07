"""Pack fitted logical SANA query scales into a stock Nunchaku partial checkpoint."""
import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from download_sana_public_nvfp4 import MODELDIR, digest, verify
from flux_dev_packed_weight_audit import PACK, packed_vector
from verify_sana_public_nvfp4 import require


BLOCKS = MODELDIR / 'transformer_blocks.safetensors'
WIDTH, PADDED = 2240, 2304
KEYS = tuple(f'transformer_blocks.{block}.cross_attn.q_linear.wcscales' for block in range(20))


def logical_scale(original):
    require(original.device.type == 'cpu' and original.dtype == torch.bfloat16 and original.shape == (PADDED,),
            'Expected one released CPU packed BF16 query scale vector')
    logical = packed_vector(original)
    require(torch.isfinite(logical).all() and (logical[:WIDTH] > 0).all(), 'Invalid stock query channel scales')
    return logical


def check_direction(delta):
    require(delta.device.type == 'cpu' and delta.dtype == torch.float32 and delta.shape == (WIDTH,)
            and torch.isfinite(delta).all(), 'Expected a finite FP32 delta for each logical query channel')


def change_scale(original, delta, gain):
    """Apply an absolute logical delta times gain, round once to BF16, and retain all padded channels."""
    check_direction(delta)
    require(math.isfinite(gain), 'Non-finite channel scale gain')
    logical = logical_scale(original)
    if gain == 0:
        return original.clone()
    proposal = logical[:WIDTH].double() + float(gain) * delta.double()
    # PyTorch on CPU narrows double to float before BF16, which can turn a near-midpoint into an exact tie.
    # Round the FP64 proposal to the BF16 quantum (7 fraction bits, minimum subnormal 2**-133).
    require(torch.isfinite(proposal).all() and (proposal > 0).all(), 'Requested gain yields an invalid positive BF16 scale')
    step = (torch.frexp(proposal).exponent - 8).clamp_min(-133)
    active = torch.ldexp(torch.ldexp(proposal, -step).round(), step).bfloat16()
    require(torch.isfinite(active).all() and (active > 0).all(), 'Requested gain yields an invalid positive BF16 scale')
    logical = torch.cat([active, logical[WIDTH:]])
    packed = PACK.pack_scale(logical[:,None], -1).reshape_as(original).contiguous()
    require(torch.equal(packed_vector(packed).view(torch.uint8), logical.view(torch.uint8)), 'Physical scale order mismatch')
    return packed


def read_stock():
    verify(BLOCKS)
    with safe_open(BLOCKS, framework='pt', device='cpu') as state:
        actual = {k for k in state.keys() if k.endswith('.cross_attn.q_linear.wcscales')}
        require(actual == set(KEYS), 'Wrong public SANA cross-attention scale targets')
        stock = {k:state.get_tensor(k) for k in KEYS}
    for val in stock.values():
        logical_scale(val)
    return stock


def same_words(a,b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.contiguous().view(torch.uint8),
                                                                     b.contiguous().view(torch.uint8))


def save_exact(path, tensors):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with TemporaryDirectory(dir=path.parent) as tmp:
            staged = Path(tmp)/'scales.safetensors'
            save_file({k:v.contiguous() for k,v in tensors.items()}, staged)
            try:
                path.hardlink_to(staged)
            except FileExistsError:
                pass
    saved = load_file(path, device='cpu')
    require(set(saved) == set(tensors) and all(same_words(v, saved[k]) for k,v in tensors.items()),
            'Existing scale file differs from this export')
    return digest(path)


def save_deltas(path, directions):
    require(set(directions) == set(KEYS), 'Expected exactly 20 query channel scale directions')
    for val in directions.values():
        check_direction(val)
    return save_exact(path, directions)


def load_deltas(path, expected_sha256):
    require(digest(Path(path)) == expected_sha256, 'Changed scale direction file')
    directions = load_file(path, device='cpu')
    require(set(directions) == set(KEYS), 'Different logical direction targets')
    for delta in directions.values():
        check_direction(delta)
    return directions


def save_overlay(path, packed):
    """Save the 20 touched, fully packed scale tensors for stock native loadDict(..., True)."""
    require(set(packed) == set(KEYS), 'Wrong set of packed scale targets')
    for v in packed.values():
        logical_scale(v)
    return save_exact(path, packed)


# Public names used by the diagnostic and the standalone materialization recipe.
save_directions = save_deltas
load_directions = load_deltas
export = save_overlay


def materialize(deltas, gain, original=None):
    """Build a partial state dict from the pinned checkpoint and absolute FP32 deltas."""
    require(set(deltas) == set(KEYS), 'Wrong query channel scale direction targets')
    stock = read_stock() if original is None else original
    require(set(stock) == set(KEYS), 'Wrong stock query channel scale targets')
    return {k:change_scale(stock[k], deltas[k], gain) for k in KEYS}


class ScaleAdapter:
    def __init__(self, direction_path, directions_sha256):
        self.direction = load_deltas(direction_path, directions_sha256)
        self.original = read_stock()

    def weights(self, gain):
        return materialize(self.direction, gain, self.original)

    def install(self, native_block, gain):
        # loadParams(partial=True) skips missing parameters; loadParam replaces a wcscales tensor at its original shape.
        native_block.m.loadDict(self.weights(gain), True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directions', type=Path, required=True)
    parser.add_argument('--directions-sha256', required=True)
    parser.add_argument('--gain', type=float, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    adapter = ScaleAdapter(args.directions, args.directions_sha256)
    result = adapter.weights(args.gain)
    signature = save_overlay(args.output, result)
    changes = sum(int((packed_vector(result[k])[:WIDTH] != packed_vector(adapter.original[k])[:WIDTH]).sum()) for k in KEYS)
    print(json.dumps(dict(sha256=signature,gain=args.gain,packed_tensors=len(result),changed_channels=changes)))


if __name__ == '__main__':
    torch.set_num_threads(2)
    main()
