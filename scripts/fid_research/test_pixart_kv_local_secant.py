"""CPU regressions for a rounded physical gain derivative inside full native-STE replay."""
from contextlib import contextmanager
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from blackwell_quant.research.deterministic_down import analytic_offsets
from deepcompressor.backend.nunchaku.utils import NunchakuWeightPacker
import pixart_kv_local_secant as shadow
from pixart_native_vjp import NativePixArtVJP, effective
from pixart_trajectory_vjp import kv_signature


NAMES = ('transformer_blocks.0.attn2.to_k', 'transformer_blocks.0.attn2.to_v')


class Core(nn.Module):
    def __init__(self, up, down, offsets):
        super().__init__()
        self.packer = NunchakuWeightPacker(4)
        self.register_buffer('proj_up', self.packer.pack_lowrank_weight(up, down=False))
        self.down = down
        self.offsets = offsets
        self.calls = 0

    def quantize(self, x):
        self.calls += 1
        h = x.float() @ self.down.float().T
        logical = torch.zeros((len(x)+255)//256*256, 32)
        logical[:len(x)] = h
        packed = torch.zeros_like(logical)
        packed.reshape(-1, 8192)[:, self.offsets] = logical.reshape(-1, 8192)
        return None, None, packed


class Projection(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.native = core
        self.in_features = self.out_features = 128

    def forward(self, x):
        _, _, packed = self.native.quantize(x.reshape(-1, self.in_features))
        h = packed.reshape(-1, 8192)[:, self.native.offsets].reshape(-1, 32)[:x.shape[0]*x.shape[1]]
        w = self.native.packer.unpack_lowrank_weight(self.native.proj_up, down=False)
        self.last_execution = 'native_nvfp4_baseline'
        return (x.float() + (h.bfloat16().float() @ w.float().T).reshape_as(x)).bfloat16()


class ProjectText(nn.Module):
    def forward(self, x):
        return x[..., :128]


@contextmanager
def fixture():
    generator = torch.Generator().manual_seed(893)
    tr = nn.Module()
    tr.transformer_blocks = nn.ModuleList([nn.Module()])
    tr.transformer_blocks[0].attn2 = nn.Module()
    tr.caption_projection = ProjectText()
    ops = object.__new__(NativePixArtVJP)
    ops.device, ops._active, ops._key = torch.device('cpu'), False, None
    ops.lut = analytic_offsets().long()
    ops.layers, ops.kv, ops.baseline, ops._bank = {}, {}, {}, {}
    for axis, name in enumerate(NAMES):
        old = (torch.randn(128, 32, generator=generator) * .1).bfloat16()
        new = (old.float() + torch.randn(128, 32, generator=generator) * .004).bfloat16()
        down = torch.eye(128)[:32].bfloat16()
        residual = torch.eye(128)
        layer = Projection(Core(old, down, ops.lut))
        setattr(tr.transformer_blocks[0].attn2, name.split('.')[-1], layer)
        ops.layers[name] = layer
        ops.baseline[name] = effective(residual, down, old)
        ops.kv[name] = (residual, down, old, new, new.float()-old.float(), axis, layer.native.proj_up.clone())
    tr.eval()
    center = torch.tensor([.5, .5], requires_grad=True)
    with ops.at(center.detach()):
        signature = kv_signature(tr)
    mask = torch.zeros(2, 300, dtype=torch.long)
    mask[0, :3] = mask[1, :17] = 1
    trace = {'conditioning': {'encoder_hidden_states': torch.randn(2, 300, 4096, generator=generator).bfloat16(),
                              'encoder_attention_mask': mask}, 'kv_sha256': signature}
    with patch.object(shadow, 'LAYERS', NAMES):
        yield SimpleNamespace(transformer=tr), ops, center, trace


class LocalSecantTest(unittest.TestCase):
    def test_exact_center_and_gain_direction_through_checkpoint_replay(self):
        with fixture() as (pipe, ops, gains, trace):
            shadow_ops = shadow.NativeShadowKV(pipe, ops)
            x = pipe.transformer.caption_projection(trace['conditioning']['encoder_hidden_states']).contiguous()
            endpoints = []
            center_outputs = []
            dy = torch.randn(x.shape, generator=torch.Generator().manual_seed(478)).bfloat16()
            for i, name in enumerate(NAMES):
                layer = ops.layers[name]
                y = []
                with torch.no_grad():
                    for radius in (-.125, .125, 0.):
                        at = gains.detach().clone()
                        at[i] += radius
                        with ops.at(at):
                            y.append(layer(x))
                endpoints.append((y[1].float()-y[0].float())/.25)
                center_outputs.append(y[2])
                layer.native.calls = 0
            with shadow_ops.at(trace, gains) as audit:
                self.assertEqual([ops.layers[n].native.calls for n in NAMES], [2, 2])
                self.assertEqual(audit['valid_tokens'], [3, 17])
                self.assertEqual(audit['physical_endpoint_calls'], 4)
                x = x.detach().requires_grad_()
                for i, name in enumerate(NAMES):
                    layer = ops.layers[name]
                    # Force non-reentrant recomputation, as in denoising trajectory_vjp.
                    y = checkpoint(lambda a: torch.sin(layer(a)), x, use_reentrant=False)
                    self.assertTrue(torch.equal(y, torch.sin(center_outputs[i])))
                    gx, gg = torch.autograd.grad(y, (x, gains), dy)
                    local = torch.cos(center_outputs[i])*dy
                    self.assertTrue(torch.equal(gx, local @ ops._bank[name][1]))
                    reference = (local.float()*endpoints[i]).sum()
                    torch.testing.assert_close(gg[i], reference)
                    self.assertEqual(gg[1-i].item(), 0.)
                    self.assertGreater(layer.native.calls, 3)
                    # Valid-token statistics exclude padded rows, while gain pullbacks use all actual dy.
                    direction = ops.kv[name][4]
                    analytic = x[..., :32].float() @ direction.T
                    for b, label in enumerate(('negative', 'positive')):
                        valid = trace['conditioning']['encoder_attention_mask'][b].bool()
                        a, s = analytic[b, valid].double(), endpoints[i][b, valid].double()
                        expected = [(a*a).sum()/len(a), (s*s).sum()/len(a), (a*s).sum()/len(a),
                                    (s==0).sum()/len(a), a.shape[-1]]
                        torch.testing.assert_close(torch.tensor(audit['branches'][label][('K','V')[i]]['moments']),
                                                   torch.tensor(expected, dtype=torch.float32))
            self.assert_restored(ops)

    def assert_restored(self, ops):
        for name, layer in ops.layers.items():
            self.assertTrue(torch.equal(layer.native.proj_up, ops.kv[name][-1]))
            self.assertNotIn('forward', layer.__dict__)
            self.assertNotIn('quantize', layer.native.__dict__)
        self.assertFalse(ops._active)

    def test_cleanup_on_second_endpoint_error_and_body_error(self):
        with fixture() as (pipe, ops, gains, trace):
            ctl = shadow.NativeShadowKV(pipe, ops)
            layer = ops.layers[NAMES[-1]]
            original = layer.native.quantize
            def failing(*args):
                value = original(*args)
                if layer.native.calls == 2:
                    raise RuntimeError('fault on upper endpoint')
                return value
            with patch.object(layer.native, 'quantize', failing), self.assertRaisesRegex(RuntimeError, 'upper endpoint'):
                with ctl.at(trace, gains):
                    self.fail('Failed endpoint cannot yield a context')
            self.assert_restored(ops)
            with self.assertRaisesRegex(ValueError, 'measured projected'):
                with ctl.at(trace, gains):
                    x = pipe.transformer.caption_projection(trace['conditioning']['encoder_hidden_states']).clone()
                    layer(x)
                    x[0, 0, 0] += 3
                    layer(x)
            self.assert_restored(ops)

    def test_invalid_signature_mask_gains_and_alias(self):
        with fixture() as (pipe, ops, gains, trace):
            ctl = shadow.NativeShadowKV(pipe, ops)
            with self.assertRaisesRegex(ValueError, 'captured K/V'):
                with ctl.at(dict(trace, kv_sha256='wrong'), gains):
                    self.fail()
            self.assert_restored(ops)
            for candidate in (torch.tensor([.4,.5], requires_grad=True), gains.detach(), gains+0):
                with self.assertRaises(ValueError), ctl.at(trace, candidate):
                    self.fail()
            with ops.at(gains.detach()), self.assertRaisesRegex(ValueError, 'inactive center'):
                with ctl.at(trace, gains):
                    self.fail()
            for wrong in (torch.zeros(2,300), torch.full((2,300), 2), torch.ones(1,300)):
                bad = dict(trace, conditioning=dict(trace['conditioning'], encoder_attention_mask=wrong))
                with self.assertRaisesRegex(ValueError, 'binary token masks'), ctl.at(bad, gains):
                    self.fail()
            self.assert_restored(ops)
            ops.layers[NAMES[1]].native.proj_up = ops.layers[NAMES[0]].native.proj_up
            with self.assertRaisesRegex(ValueError, 'Shared'):
                shadow.NativeShadowKV(pipe, ops)

    def test_radius_shape_guards(self):
        with fixture() as (pipe, ops, gains, trace):
            for h in (0., -1., float('inf'), 1e-40):
                with self.assertRaises(ValueError):
                    shadow.NativeShadowKV(pipe, ops, h=h)
            with self.assertRaisesRegex(ValueError, 'aligned'):
                shadow._GainSecant.apply(torch.zeros(3,2).bfloat16(), gains[1], torch.zeros(2,3))


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
