import unittest
import numpy as np
import torch

from sana_head_step_math import chord_minimum,interpolate_head
from verify_deployment_table import gaussian_fid


class StepMath(unittest.TestCase):
    def test_known_interior_minimum(self):
        rng=np.random.default_rng(13)
        x=rng.normal(size=(17,11)); z=rng.normal(size=x.shape)
        target=x+.31*(z-x)
        result=chord_minimum(x,z,target)
        self.assertLess(abs(result['alpha']-.31),.001)
        self.assertLessEqual(result['score']-result['lower_bound'],result['tolerance'])
        self.assertAlmostEqual(result['score'],gaussian_fid(x+result['alpha']*(z-x),target),places=10)

    def test_bound_covers_dense_values_on_unequal_banks(self):
        rng=np.random.default_rng(96)
        for n,m,d in [(9,12,16),(5,14,3)]:
            x,z,r=rng.normal(size=(n,d)),rng.normal(size=(n,d)),rng.normal(size=(m,d))
            out=chord_minimum(x,z,r)
            dense=min(gaussian_fid(x+t*(z-x),r) for t in np.linspace(0,1,257))
            self.assertLessEqual(out['lower_bound'],dense+1e-12)
            self.assertLessEqual(out['score'],dense+out['tolerance'])
            self.assertAlmostEqual(out['half_score'],gaussian_fid((x+z)/2,r),places=10)

    def test_identical_endpoints_prefer_stock_and_rounding_preserves_physical_words(self):
        x=np.eye(5)
        self.assertEqual(chord_minimum(x,x,x)['alpha'],0)
        a=torch.tensor([1.0625,-1.25],dtype=torch.bfloat16)
        b=torch.tensor([.96875,-1.3125],dtype=torch.bfloat16)
        self.assertTrue(torch.equal(interpolate_head(a,b,0),a))
        self.assertTrue(torch.equal(interpolate_head(a,b,1),b))
        self.assertTrue(torch.equal(interpolate_head(a,b,.5),((a.double()+b.double())/2).bfloat16()))
