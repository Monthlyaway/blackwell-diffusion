"""Small CPU checks of the signed per-output direction and native packed Q/K invariance."""
from unittest import TestCase, main

import torch

import flux_dev_v_row_calibration as study


class VRowCalibration(TestCase):
    def test_zero_reversal_and_clipping(self):
        dot=torch.tensor([0.,.001,-.003,.1,-.2],dtype=torch.float64)
        energy=torch.tensor([0.,.1,.5,1.,1.],dtype=torch.float64)
        c=study.correction(dot,energy)
        torch.testing.assert_close(c,torch.tensor([0.,-.01,.006,-1/32,1/32],dtype=c.dtype))
        self.assertTrue(torch.equal(study.correction(-dot,energy),-c))
        generator=torch.Generator().manual_seed(33)
        unit=torch.randn(5,32,generator=generator).bfloat16()
        expected=((1.+c).float()[:,None]*unit.float()).bfloat16()
        self.assertTrue(torch.equal(study.scaled_rows(unit,c,1),expected))
        self.assertTrue(torch.equal(study.scaled_rows(unit,-c,-1),expected))
        self.assertTrue(torch.equal(study.scaled_rows(unit,c,0),unit))
        self.assertTrue(torch.equal(study.scaled_rows(unit,c,1)[0],unit[0]))

    def test_physical_bf16_rounding_is_after_float32_multiplication(self):
        u=torch.full((1,32),1.5,dtype=torch.bfloat16)
        c=torch.tensor([.0035],dtype=torch.float64)
        after=study.scaled_rows(u,c,1)
        prematurely_rounded=(((1+c).bfloat16().float())[:,None]*u.float()).bfloat16()
        self.assertTrue(torch.all(after==1.5078125))
        self.assertFalse(torch.equal(after,prematurely_rounded))

    def test_packed_states_preserve_qk_and_physical_rank32_unit(self):
        generator=torch.Generator().manual_seed(87)
        unit=torch.randn(384,32,generator=generator).bfloat16()
        c=torch.linspace(-1/32,1/32,128,dtype=torch.float64)
        p0=study.PACK.pack_lowrank_weight(unit,down=False)
        self.assertTrue(torch.equal(study.packed_state(unit,c,0),p0))
        for alpha in (-1,1):
            physical=study.packed_state(unit,c,alpha)
            logical=study.PACK.unpack_lowrank_weight(physical,down=False)
            self.assertTrue(torch.equal(logical[:256],unit[:256]))
            self.assertTrue(torch.equal(logical[256:],study.scaled_rows(unit[256:],c,alpha)))
            self.assertNotEqual(study.raw_hash(physical),study.raw_hash(p0))

    def test_dense_weight_loss_improves_in_local_full_precision_direction(self):
        g=torch.Generator().manual_seed(513)
        up=torch.randn(8,32,generator=g).bfloat16()
        down=torch.randn(32,128,generator=g).bfloat16().double()
        res=torch.randn(8,128,generator=g,dtype=torch.float64)
        target=res+.98*(up.double()@down)
        branch=up.double()@down
        error=res+branch-target
        c=study.correction((error*branch).sum(1),branch.square().sum(1))
        self.assertTrue(torch.allclose(c,torch.full_like(c,-.02)))
        losses=[float((res+study.scaled_rows(up,c,a).double()@down-target).square().sum()) for a in (1,0,-1)]
        self.assertLess(losses[0],losses[1])
        self.assertLess(losses[1],losses[2])


if __name__=='__main__':
    torch.set_num_threads(2)
    main()
