"""CPU checks for the complete empirical FID and image-to-latent VJP boundaries."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import pixart_trajectory_metric as metric


class Decoder(torch.nn.Module):
    dtype = torch.bfloat16
    device = torch.device('cpu')
    config = SimpleNamespace(scaling_factor=1.)

    def decode(self, latent, return_dict):
        return (latent[:,:3].repeat_interleave(8,dim=2).repeat_interleave(8,dim=3),)


class MetricTests(unittest.TestCase):
    def test_whole_reference_direction(self):
        study = metric.REAL.parent.parent/'pixart/masked_kv_fid_v1'
        rows = metric.read(study/'search200.json')[:40]
        real = metric.training_reference(rows)
        with np.load(study/'search/features/svd32.npz', allow_pickle=False) as z:
            self.assertEqual(z['ids'][:40].tolist(),[r['id'] for r in rows])
            x = z['features'][:40].astype(np.float64)
        fid, cot = metric.objective(x, real)
        self.assertGreater(fid, 0.)
        direction = np.sign(cot)
        h = 1.e-6
        fd = (metric.fid_terms(x+h*direction,real)['fid']-metric.fid_terms(x-h*direction,real)['fid'])/(2*h)
        np.testing.assert_allclose(fd, np.vdot(direction,cot),rtol=1e-7,atol=1e-6)
        with self.assertRaisesRegex(ValueError,'2500'):
            metric.objective(x,real[:-1])
        with self.assertRaisesRegex(ValueError,'overlaps'):
            metric.training_reference(metric.read(metric.REAL/'manifest.json')[:2])

    def test_endpoint_in_outer_inference_mode(self):
        feat = np.ones((1,2048),np.float32)
        weights = np.full(2048,.125)
        pipe = SimpleNamespace(vae=Decoder().eval())
        gpu = SimpleNamespace(device='cuda',batch_size=8,assets=Path('/tmp'),fid_features=lambda paths:feat.copy())
        cpu = SimpleNamespace(device='cpu',batch_size=1,assets=gpu.assets)
        def cpu_vjp(decoded,cpu_evaluator,g,official):
            torch.testing.assert_close(g,torch.tensor(weights,dtype=torch.float32).reshape_as(g))
            return torch.ones_like(decoded)*.125, {'test_cpu_forward_match':True}
        with TemporaryDirectory() as temp, patch.object(metric,'cpu_features_and_vjp',side_effect=cpu_vjp), torch.inference_mode():
            z = torch.zeros((1,4,128,128),dtype=torch.bfloat16)
            png = Path(temp)/'image.png'
            Image.fromarray(np.full((1024,1024,3),128,dtype=np.uint8)).save(png)
            grad, audit = metric.latent_cotangent(pipe,gpu,cpu,z,png,feat[0],weights)
            self.assertEqual(grad.dtype, torch.float32)
            self.assertTrue(audit['exact_rgb'])
            torch.testing.assert_close(grad[:,:3],torch.full_like(grad[:,:3],8.))
            self.assertEqual(grad[:,3].count_nonzero(),0)
            zero,_ = metric.latent_cotangent(pipe,gpu,cpu,z,png,feat[0],weights*0)
            self.assertEqual(zero.count_nonzero(),0)
            with self.assertRaisesRegex(ValueError,'singleton PNG features'):
                metric.latent_cotangent(pipe,gpu,cpu,z,png,feat[0]*.9,weights)
            Image.fromarray(np.full((1024,1024,3),129,dtype=np.uint8)).save(png)
            with self.assertRaisesRegex(ValueError,'VAE replay'):
                metric.latent_cotangent(pipe,gpu,cpu,z,png,feat[0],weights)


if __name__=='__main__':
    unittest.main()
