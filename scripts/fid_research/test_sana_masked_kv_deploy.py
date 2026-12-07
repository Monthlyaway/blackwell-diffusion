"""CPU checks for the logical-to-physical SANA K/V up update and ordinary installation."""
from __future__ import annotations

import math
from unittest import TestCase, main

from deepcompressor.backend.nunchaku.utils import NunchakuWeightPacker
from nunchaku.models.linear import SVDQW4A4Linear
import torch
from torch import nn

from blackwell_quant.native import NativeQuantLinear, build_native
import sana_masked_kv_deploy as deploy


def shell(original):
    # Use the vendor constructor to establish real dtype, dimension, and rank metadata.
    layer = NativeQuantLinear.__new__(NativeQuantLinear)
    nn.Module.__init__(layer)
    layer.in_features = layer.out_features = 2240
    layer.physical_in = layer.physical_out = 2304
    layer.rank = layer.physical_rank = 32
    layer.permutation, layer.outer, layer.spatial, layer.image_tokens = None, "unit", False, False
    layer.native = SVDQW4A4Linear(2304, 2304, rank=32, precision="nvfp4", torch_dtype=torch.bfloat16, device="meta")
    layer.native.proj_up = nn.Parameter(deploy.pack_up(original), requires_grad=False)
    return layer


class DeploymentTests(TestCase):
    @classmethod
    def setUpClass(cls):
        generator = torch.Generator().manual_seed(12)
        cls.proposals = {name: tuple(torch.randn(deploy.SHAPE, generator=generator).bfloat16() for _ in range(2))
                         for name in deploy.NAMES}

    def transformer(self):
        result = nn.Module()
        result.transformer_blocks = nn.ModuleList()
        result.other = nn.Linear(4, 4)
        for i in range(20):
            block = nn.Module()
            block.attn2 = nn.Module()
            for axis in ("k", "v"):
                name = f"transformer_blocks.{i}.attn2.to_{axis}"
                setattr(block.attn2, "to_" + axis, shell(self.proposals[name][0]))
            result.transformer_blocks.append(block)
        return result

    def test_production_converter_matches_packed_up_including_padding(self):
        original = self.proposals[deploy.NAMES[0]][0]
        layer = build_native(torch.zeros((2240,2240)), torch.zeros((32,2240)), original,
                             scales=torch.ones((2240,140)), global_scale=1.)
        packed = deploy.pack_up(original)
        self.assertTrue(torch.equal(layer.native.proj_up.view(torch.int16), packed.view(torch.int16)))
        logical = NunchakuWeightPacker(4).unpack_lowrank_weight(packed, down=False)
        self.assertTrue(torch.equal(logical[:2240], original))
        self.assertEqual(logical[2240:].count_nonzero(), 0)
        self.assertEqual(logical.shape, (2304,32))

    def test_axes_and_bf16_interpolation(self):
        bank = deploy.packed_weights(self.proposals, .25, 1.)
        packer = NunchakuWeightPacker(4)
        for name, (a, b) in self.proposals.items():
            expected = (.75*a.double() + .25*b.double()).bfloat16() if name.endswith("to_k") else b
            actual = packer.unpack_lowrank_weight(bank[name], down=False)
            self.assertTrue(torch.equal(actual[:2240], expected))
            self.assertEqual(actual[2240:].count_nonzero(), 0)

    def test_roundtrip_and_unmodified_other_projections(self):
        transformer = self.transformer()
        other = transformer.other.weight.detach().clone()
        live = deploy.PackedKV(transformer, self.proposals)
        kernels = [transformer.get_submodule(name).native for name in deploy.NAMES]
        down = [module.proj_down for module in kernels]
        codes = [module.qweight for module in kernels]
        wtscale = [module.wtscale for module in kernels]
        for k,v in ((0.,0.), (.25,.5), (0.,1.), (0.,0.)):
            sha = live.set_gains(k,v)
            self.assertEqual(sha, deploy.packed_hash(self.proposals,k,v))
            expected = deploy.packed_weights(self.proposals,k,v)
            for name in deploy.NAMES:
                self.assertTrue(torch.equal(live.targets[name].view(torch.int16), expected[name].view(torch.int16)))
        self.assertTrue(torch.equal(other,transformer.other.weight))
        for i,module in enumerate(kernels):
            self.assertIs(module.qweight,codes[i])
            self.assertIs(module.proj_down,down[i])
            self.assertEqual(module.wtscale,wtscale[i])

    def test_rejects_different_base_and_wrong_precision(self):
        transformer = self.transformer()
        last = transformer.get_submodule(deploy.NAMES[-1]).native
        last.proj_up[0,0] = 123
        with self.assertRaisesRegex(ValueError, "original differs"):
            deploy.PackedKV(transformer, self.proposals)
        last.precision = "int4"
        with self.assertRaisesRegex(ValueError, "native NVFP4"):
            deploy.PackedKV(transformer, self.proposals)

    def test_rejects_invalid_coordinate_shape_and_wrong_layer_names(self):
        for k,v in ((-.01,1.), (1.,1.01), (math.nan,0.), (0.,math.inf)):
            with self.assertRaises(ValueError):
                deploy.packed_weights(self.proposals,k,v)
        with self.assertRaises(ValueError):
            deploy.packed_weights({},0.,0.)
        name = deploy.NAMES[0]
        pair = self.proposals[name]
        for bad in ((pair[0].T,pair[1]), (pair[0],pair[1].float()), (pair[0],torch.full_like(pair[1],math.nan))):
            with self.assertRaises(ValueError):
                deploy.packed_weights({**self.proposals,name:bad},1.,1.)


if __name__ == "__main__":
    main()
