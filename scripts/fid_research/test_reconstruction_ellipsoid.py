import tempfile
from pathlib import Path
import unittest

from safetensors.torch import load_file
import torch

from pixart_reconstruction_ellipsoid import describe,energy,save_weight,select,solve


class Ellipsoid(unittest.TestCase):
    def setUp(self):
        gen=torch.Generator().manual_seed(3190)
        self.h=torch.randn(18,4,generator=gen,dtype=torch.float64)
        self.err=torch.randn(18,3,generator=gen,dtype=torch.float64)
        self.g=torch.randn(3,4,generator=gen,dtype=torch.float64)
        self.e=self.err.T@self.h/len(self.h)
        self.G=self.h.T@self.h/len(self.h)

    def test_metric_boundary_and_exact_mse_normalization(self):
        ds,A,stats=solve(self.e,self.G,self.g)
        c=ds['teacher_center']
        d=ds['constrained_full']
        self.assertLess(describe(c,self.e,A,self.g)['regularized_mse_delta'],0)
        self.assertAlmostEqual(describe(d,self.e,A,self.g)['regularized_mse_delta'],0,places=12)
        self.assertLess(describe(ds['constrained_half'],self.e,A,self.g)['regularized_mse_delta'],0)
        self.assertAlmostEqual(describe(d,self.e,A,self.g)['predicted_fid_decrease'],stats['theoretical_max_fid_decrease'],places=12)
        self.assertAlmostEqual(float(energy(d,A)),float(energy(ds['fid_only_matched_norm'],A)),places=12)
        for x in ds.values():
            direct=(self.err+self.h@x.T).square().mean()-self.err.square().mean()
            predicted=describe(x,self.e,A,self.g)['regularized_mse_delta']
            self.assertAlmostEqual(predicted,float(direct+stats['ridge']*x.square().sum()/len(self.e)),places=12)
        gen=torch.Generator().manual_seed(42)
        for _ in range(128):
            u=torch.randn(d.shape,generator=gen,dtype=torch.float64)
            alt=c+u*(energy(c,A)/energy(u,A)).sqrt()
            self.assertGreaterEqual(float((self.g*alt).sum()),float((self.g*d).sum())-1.e-12)
        # The physical gradient is an output-by-rank matrix, and the natural direction is a right solve.
        direction=(d-c)@A
        self.assertLess(float((direction/direction.norm()+self.g/self.g.norm()).norm()),1.e-12)
        ds2,_,_=solve(self.e,self.G,10*self.g)
        torch.testing.assert_close(ds2['constrained_full'],d)
        ds3,_,_=solve(0*self.e,self.G,self.g)
        self.assertFalse(ds3['constrained_full'].any())
        ds4,_,_=solve(self.e,self.G,0*self.g)
        self.assertFalse(ds4['constrained_full'].any())

    def test_physical_gate_and_shared_baseline_save(self):
        def row(mse,q,improvement):
            return dict(train_mse=mse,regularized_mse_delta=q,predicted_fid_decrease=improvement)
        rows=dict(original=row(.1,0,0),constrained_full=row(.11,-.01,3),constrained_half=row(.099,-.005,1.5))
        self.assertEqual(select(rows,.1),'constrained_half')
        rows['constrained_full']=row(.09,.001,10)
        self.assertEqual(select(rows,.1),'constrained_half')
        rows['constrained_half']=row(.09,-.01,-1)
        self.assertEqual(select(rows,.1),'original')
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'frozen.safetensors'
            base=torch.ones(1152,32,dtype=torch.bfloat16)
            save_weight(p,base,base)
            params=load_file(str(p))
            self.assertTrue(torch.equal(params['logical_up'],params['original_up']))
            save_weight(p,base,base)
            with self.assertRaisesRegex(ValueError,'changed'):
                save_weight(p,base,base*2)


if __name__=='__main__':
    unittest.main()
