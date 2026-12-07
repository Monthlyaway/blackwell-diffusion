"""Independent CPU fixtures for SANA CFG velocity calibration and native-head export."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from safetensors.torch import save_file

import torch
from torch.nn import functional as F

import sana_public_velocity_fit as fit


class VelocityFitTests(unittest.TestCase):
    def test_cfg_promotes_bf16_and_only_affine_offset_cancels_in_contrast(self):
        generator = torch.Generator().manual_seed(447)
        velocity = torch.randn((3, 2, 5, 32), generator=generator).bfloat16()
        velocity[0, :, 0, 0] = torch.tensor([1., 1.0078125], dtype=torch.bfloat16)
        negative, positive = velocity[:, 0].float(), velocity[:, 1].float()
        expected = {
            'uncond': negative, 'cond': positive,
            'difference': positive - negative, 'guided': negative + 4.5 * (positive-negative),
        }
        actual = fit.branch_views(velocity)
        for mode, field in expected.items():
            self.assertTrue(torch.equal(field.double(), actual[mode].double()), mode)
        self.assertNotEqual(float(expected['guided'][0, 0, 0]), float(expected['guided'][0, 0, 0].bfloat16()))

        a = torch.eye(32, dtype=torch.double)
        a[1, 7] = -0.5
        b = torch.linspace(-.25, .25, 32, dtype=torch.double)
        transformed = velocity.double() @ a.T + b
        branched = fit.branch_views(transformed)
        self.assertTrue(torch.allclose(branched['guided'].double(), expected['guided'].double() @ a.T + b,
                                       rtol=2e-6, atol=2e-6))
        self.assertTrue(torch.allclose(branched['difference'].double(), expected['difference'].double() @ a.T,
                                       rtol=2e-6, atol=2e-6))

    def test_pixel_gather_agrees_with_independent_channel_first_coordinates(self):
        # All four non-singleton axes have length 32 in an actual branch tensor.
        # Coordinate-coded values below distinguish swaps that keep the same shape.
        t = torch.arange(20)[:, None, None, None, None]
        cfg = torch.arange(2)[None, :, None, None, None]
        channel = torch.arange(32)[None, None, :, None, None]
        y = torch.arange(32)[None, None, None, :, None]
        x = torch.arange(32)[None, None, None, None, :]
        velocity = (t + 2*cfg + 3*channel + y - x).bfloat16()
        flat = fit.field_rows(velocity)
        self.assertEqual(flat.shape, (20, 2, 1024, 32))
        locations = torch.tensor([0, 1, 11, 31, 32, 33, 65, 91, 107, 219, 262, 382, 669, 817, 962, 1023])
        sampled = flat[:, :, locations, :]
        oracle = torch.stack([velocity[:, :, :, pos//32, pos%32] for pos in locations.tolist()], dim=2)
        self.assertTrue(torch.equal(sampled, oracle))

    def test_ridge_towards_identity_and_unpenalized_intercept(self):
        # This centered design has equal channel variance and zero cross-covariances,
        # so identity-regularized diagonal and matrix solutions have closed forms.
        n = 32
        identity = torch.eye(n, dtype=torch.float64)
        shift = torch.linspace(-2., 1., n, dtype=torch.float64)
        x = torch.cat((identity, -identity)) + shift
        m = identity.clone()
        m[0, 0] = 2.
        m[1, 3] = -.75
        m[3, 1] = .125
        b = torch.linspace(1., 2., n, dtype=torch.float64)
        y = x @ m.T + b
        models = {family: fit.fit_affine(x, y, family, ridge=.01) for family in ('diagonal', 'full')}
        for mode, unconstrained in [('diagonal', torch.diag(m.diag())), ('full', m)]:
            matrix, offset = models[mode]
            expected = identity + (unconstrained-identity)/1.01
            self.assertTrue(torch.allclose(matrix.double(), expected, rtol=1e-11, atol=1e-11), mode)
            self.assertTrue(torch.allclose(offset.double(), y.mean(0) - expected @ x.mean(0), atol=1e-11), mode)

        full = x @ models['full'][0].T + models['full'][1]
        diagonal = x @ models['diagonal'][0].T + models['diagonal'][1]
        self.assertLess(float((full-y).square().mean()), float((diagonal-y).square().mean())/100.)

    def test_row_reader_rejects_changed_seed_positions_or_run(self):
        # Write only temporary synthetic captures. Both independent branch copies must
        # share the same framed time and expected seed-specific spatial positions.
        row = dict(id='fixture', filename='fixture-row', seed=7321)
        bind = dict(run='registered-run')
        timestep = torch.arange(20, 0, -1, dtype=torch.float32).view(-1, 1).repeat(1, 2)
        gate = dict(ts=timestep[:, 0].tolist(), timestep_scale=1.)
        velocity_shape = (20, 2, 32, 32, 32)
        tensors = {k: torch.zeros(velocity_shape, dtype=torch.bfloat16) for k in ['native', 'teacher', 'native_repeat']}
        tensors.update(latent=torch.zeros((20, 32, 32, 32), dtype=torch.bfloat16),
                       head_input=torch.zeros((20, 2, 16, 2240), dtype=torch.bfloat16), timestep=timestep,
                       spatial_positions=torch.randperm(1024, generator=torch.Generator().manual_seed(row['seed']))[:16].sort().values)
        meta = dict(run=bind['run'], id=row['id'], seed=str(row['seed']))
        with TemporaryDirectory() as temp, patch.object(fit.cap, 'CACHE', Path(temp)), patch.object(fit, 'read', return_value=gate):
            path = Path(temp) / 'fixture-row.safetensors'
            save_file(tensors, str(path), metadata=meta)
            recovered = fit.load_row(row, bind)
            self.assertTrue(torch.equal(recovered['spatial_positions'], tensors['spatial_positions']))
            with self.assertRaises(ValueError):
                fit.load_row(dict(row, seed=99), bind)
            with self.assertRaises(ValueError):
                fit.load_row(row, dict(run='other'))
            del recovered
            changed = tensors['spatial_positions'].roll(1)
            save_file(dict(tensors, spatial_positions=changed), str(path), metadata=meta)
            with self.assertRaises(ValueError):
                fit.load_row(row, bind)
            swapped_t = timestep[:, [0, 1]].clone()
            swapped_t[4, 1] = swapped_t[5, 1]
            save_file(dict(tensors, timestep=swapped_t), str(path), metadata=meta)
            with self.assertRaises(ValueError):
                fit.load_row(row, bind)

    def test_direct_bf16_rounding_on_both_sides_of_nearest_even_ties(self):
        half = 1. + 2.**-8
        eps = 2.**-39
        values = torch.tensor([half-eps, half, half+eps, -half+eps, -half, -half-eps], dtype=torch.float64)
        expected = torch.tensor([1., 1., 1.0078125, -1., -1., -1.0078125], dtype=torch.bfloat16)
        self.assertTrue(torch.equal(fit.round_bf16(values), expected))

    def test_export_reproduces_physical_weight_and_bias_in_bf16(self):
        generator = torch.Generator().manual_seed(20267)
        head = {'weight': torch.randn(32, 2240, generator=generator).bfloat16(),
                'bias': torch.randn(32, generator=generator).bfloat16()}
        original = {k:v.clone() for k, v in head.items()}
        identity = torch.eye(32, dtype=torch.float64)
        zero = torch.zeros(32, dtype=torch.float64)
        same = fit.fold_head(head, identity, zero)
        self.assertEqual(set(same), set(head))
        self.assertTrue(all(torch.equal(head[k].view(torch.int16), same[k].view(torch.int16)) for k in head))

        # The first two rows form an asymmetric transform so a transposed matrix,
        # an unfolded bias or an in-place mutation all affect the expected result.
        matrix = identity.clone()
        matrix[:2, :2] = torch.tensor([[.75, -.5], [.125, 1.25]], dtype=torch.float64)
        offset = zero.clone()
        offset[:2] = torch.tensor([.5, -.25], dtype=torch.float64)
        out = fit.fold_head(head, matrix, offset)
        self.assertTrue(all(v.dtype == torch.bfloat16 for v in out.values()))
        self.assertTrue(all(torch.equal(original[k], head[k]) for k in head))
        w, b = head['weight'].double(), head['bias'].double()
        expected_w = torch.stack((.75*w[0]-.5*w[1], .125*w[0]+1.25*w[1]))
        expected_b = torch.stack((.75*b[0]-.5*b[1]+.5, .125*b[0]+1.25*b[1]-.25))
        self.assertTrue(torch.equal(out['weight'][:2], expected_w.bfloat16()))
        self.assertTrue(torch.equal(out['bias'][:2], expected_b.bfloat16()))
        self.assertTrue(torch.equal(out['weight'][2:], head['weight'][2:]))
        self.assertTrue(torch.equal(out['bias'][2:], head['bias'][2:]))

        hidden = torch.randn(24, 2240, generator=generator).bfloat16()
        physical = F.linear(hidden, out['weight'], out['bias'])
        posthoc = F.linear(hidden, **head).double() @ matrix.T + offset
        # Rounding both exported parameters and the physical BF16 head output
        # changes the result relative to an affine map over rounded stock outputs.
        self.assertGreater(float((physical.double()-posthoc.double()).abs().max()), 0.)


if __name__ == '__main__':
    unittest.main()
