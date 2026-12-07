"""Compare the blocked diagnostics to an independent full-width Q/DQ forward on CPU."""
import unittest
import torch
import flux_dev_text_ff_smooth_floor as study


class SmoothFloorTests(unittest.TestCase):
    def test_every_sampled_output_matches_dense_full_width_evaluation(self):
        rng=torch.Generator().manual_seed(77)
        cols=48
        x=torch.randn(83,cols,generator=rng).bfloat16()
        unit=torch.ones(cols,dtype=torch.bfloat16)
        unit[[1,4,17]]=2**-16
        x[:,[1,4,17]]*=.025
        mask=unit.float()<study.LIMIT
        sm={k:torch.where(mask,unit.clamp_min(v),unit) if v else unit for k,v in study.FLOORS.items()}
        teacher=torch.randn(6,cols,generator=rng).double()
        resid=torch.randn(6,cols,generator=rng).double()
        up=torch.randn(6,4,generator=rng).bfloat16()
        down=torch.randn(4,cols,generator=rng).double()
        out=study.prompt(x,teacher,resid,up,down,sm,mask)
        truth=x.double()@teacher.T
        low=(x.double()@down.T).bfloat16().double()@up.double().T
        baseline=None
        for tag,s in sm.items():
            raw=(x/s).float()
            y=study.nvfp4(raw,outer='unit',round_scale_first=False).double()@resid.T+low
            if baseline is None:
                baseline=y
            r=out[tag]
            torch.testing.assert_close(torch.tensor(r['per_output_row_sse'],dtype=torch.float64),(y-truth).square().sum(0))
            torch.testing.assert_close(torch.tensor(r['per_output_row_delta_from_unit_sse'],dtype=torch.float64),(y-baseline).square().sum(0))
            changed=sum(v['microscale_changes'] for k,v in r['stats'].items() if k.startswith('columns_'))
            self.assertEqual(changed,r['stats']['target_dominates']['microscale_changes'])
            self.assertEqual(r['stats']['other_or_tie']['neighbor_decoded_changed'],0)
        self.assertTrue(out['p7']['stats']['target_dominates']['microscale_changes']>0)


if __name__=='__main__':
    unittest.main()
