"""Pack and install mask-fitted SANA cross-attention up factors on the ordinary NVFP4 path."""
from __future__ import annotations

import hashlib
import math

from deepcompressor.backend.nunchaku.utils import NunchakuWeightPacker
import torch
from torch.nn import functional as F

from blackwell_quant.native import NativeQuantLinear
from sana_masked_kv_proposal import NAMES, SHAPE

PHYSICAL = (2304, 32)


def pack_up(matrix):
    """Convert [2240,32] BF16 logical values to Nunchaku's padded [2304,32] up layout."""
    if (matrix.shape != SHAPE or matrix.dtype != torch.bfloat16 or matrix.device.type != "cpu"
            or not torch.isfinite(matrix).all()):
        raise ValueError("Expected a finite CPU BF16 [2240,32] logical SANA up matrix")
    padded = F.pad(matrix, (0, 0, 0, PHYSICAL[0] - SHAPE[0]))
    return NunchakuWeightPacker(4).pack_lowrank_weight(padded.contiguous(), down=False)


def packed_weights(proposals, k, v):
    """Interpolate in logical FP64, round once to BF16, then pad and pack like NativeQuantLinear."""
    if set(proposals) != set(NAMES) or not all(math.isfinite(g) and 0 <= g <= 1 for g in (k, v)):
        raise ValueError("Require all 40 K/V projection pairs and two finite gains in [0,1]")
    result = {}
    for name in NAMES:
        original, proposed = proposals[name]
        if any(t.dtype != torch.bfloat16 or t.shape != SHAPE or t.device.type != "cpu" for t in (original, proposed)):
            raise ValueError(f"Invalid logical up-factor pair at {name}")
        gain = v if name.endswith("to_v") else k
        # The endpoint fast paths preserve the exact byte representation, including signed zero.
        if gain == 0:
            matrix = original
        elif gain == 1:
            matrix = proposed
        else:
            matrix = (original.double() + gain * (proposed.double() - original.double())).bfloat16()
        result[name] = pack_up(matrix)
    return result


def _hash_bank(bank):
    checksum = hashlib.sha256()
    for name in NAMES:
        checksum.update(name.encode() + b"\0")
        checksum.update(bank[name].contiguous().view(torch.uint8).numpy().data)
    return checksum.hexdigest()


def packed_hash(proposals, k, v):
    """Hash the actual bytes of the 40 packed up factors with layer names in block order."""
    return _hash_bank(packed_weights(proposals, k, v))


class PackedKV:
    """Switch precomputed physical weights between ordinary single-image SANA calls."""

    def __init__(self, transformer, proposals):
        from nunchaku.models.linear import SVDQW4A4Linear

        self.targets = {}
        self.proposals = proposals
        baseline = packed_weights(proposals, 0, 0)
        for name in NAMES:
            layer = transformer.get_submodule(name)
            if (not isinstance(layer, NativeQuantLinear) or not isinstance(layer.native, SVDQW4A4Linear)
                    or layer.native.precision != "nvfp4" or layer.outer != "unit" or layer.spatial or layer.image_tokens
                    or layer.permutation is not None or (layer.in_features, layer.out_features) != (2240, 2240)
                    or (layer.physical_in, layer.physical_out, layer.rank, layer.physical_rank) != (2304, 2304, 32, 32)
                    or layer.native.rank != 32 or layer.native.proj_down.dtype != torch.bfloat16):
                raise ValueError(f"Expected the ordinary native NVFP4 rank32 SANA projection at {name}")
            target = layer.native.proj_up
            if (target.shape != PHYSICAL or target.dtype != torch.bfloat16
                    or not torch.equal(target.detach().cpu().view(torch.int16), baseline[name].view(torch.int16))):
                raise ValueError(f"Packed logical original differs from the live SVD32 native up factor at {name}")
            self.targets[name] = target
        if len({(t.device, t.data_ptr()) for t in self.targets.values()}) != len(NAMES):
            raise ValueError("SANA up-factor storage aliases across independent projections")
        self.current = _hash_bank(baseline)
        self._cache = {(0., 0.): (self.current, {n: t.detach().clone() for n, t in self.targets.items()})}

    @torch.no_grad()
    def set_gains(self, k, v):
        key = (k, v)
        if key not in self._cache:
            bank = packed_weights(self.proposals, k, v)
            checksum = _hash_bank(bank)
            self._cache[key] = (checksum, {n: t.to(self.targets[n].device) for n, t in bank.items()})
        checksum, bank = self._cache[key]
        if self.current != checksum:
            self.current = None
            for name, target in self.targets.items():
                target.copy_(bank[name])
            self.current = checksum
        return checksum
