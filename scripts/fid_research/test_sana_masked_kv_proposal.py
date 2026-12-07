"""CPU regressions for SANA masked CFG calibration and logical factor exports."""
import copy
from unittest import TestCase, main
from unittest.mock import patch
import torch

import sana_masked_kv_proposal as fit


class ProposalTests(TestCase):
    def test_prompt_and_branch_masses_are_length_independent(self):
        weights,branch=fit.token_population([[1,2],[1,6]])
        expected=torch.tensor([.25,.125,.125,.25]+[1/24]*6,dtype=torch.float64)
        torch.testing.assert_close(weights,expected)
        self.assertEqual(branch.tolist(),[0,1,1,0]+[1]*6)
        self.assertAlmostEqual(weights[branch==0].sum().item(),.5)
        self.assertAlmostEqual(weights[branch==1].sum().item(),.5)
        with self.assertRaises(ValueError):
            fit.token_population([[1,0]])

    def test_masked_rows_preserve_negative_then_positive_order(self):
        x=torch.zeros((1,300,2304),dtype=torch.bfloat16)
        mask=torch.zeros((1,300),dtype=torch.long)
        nmask=mask.clone()
        nmask[0,0]=1
        mask[0,2]=mask[0,7]=1
        x[0,:,0]=torch.arange(300)
        neg=x.clone(); neg[0,0,0]=-3
        state=dict(model='sana',prompt='example',encoder_provenance_sha256='enc',
                   kwargs=dict(prompt_embeds=x,prompt_attention_mask=mask,negative_prompt_embeds=neg,negative_prompt_attention_mask=nmask))
        val,counts=fit.active_caption_tokens(state,dict(prompt='example'),'enc')
        self.assertEqual(counts,[1,2])
        self.assertEqual(val[:,0].tolist(),[-3.,2.,7.])
        with self.assertRaises(ValueError):
            fit.active_caption_tokens(state,dict(prompt='other'),'enc')
        state['kwargs']['negative_prompt_attention_mask'][0,1]=1
        with self.assertRaises(ValueError):
            fit.active_caption_tokens(state,dict(prompt='example'),'enc')

    def test_weighted_ridge_orientation_and_mse(self):
        # Solve the same ridge problem independently by augmenting weighted least squares with R identity rows.
        counts=[[1,2],[1,4]]
        wt,branch=fit.token_population(counts)
        h=torch.tensor([[.5,2.],[1.,-1.],[1.5,0.],[2.,3.],[3.,1.],[4.,-2.],[2.,0.],[.5,1.]],dtype=torch.float64)
        d=torch.tensor([[1.,-3.],[2.,1.5],[-1.,.75]],dtype=torch.float64)
        original=torch.tensor([[.25,1.],[-.5,-.75],[1.,.5]],dtype=torch.bfloat16)
        base=h@original.double().T+.25
        target=base+h@d.T+torch.linspace(0,1,len(h),dtype=torch.float64)[:,None]
        proposal,ridge=fit.phi_update(h,target,base,wt,original)
        lam=.05*sum(float((wt*h[:,i]**2).sum()) for i in range(2))/2
        self.assertAlmostEqual(ridge,lam)
        a=torch.cat((wt.sqrt()[:,None]*h,torch.eye(2,dtype=h.dtype)*lam**.5))
        b=torch.cat((wt.sqrt()[:,None]*(target-base),torch.zeros((2,3),dtype=h.dtype)))
        expect=(original.double()+torch.linalg.lstsq(a,b).solution.T).bfloat16()
        self.assertTrue(torch.equal(expect,proposal))
        err=fit.mse(target,base,wt,branch)
        rows=(target-base).square().mean(1)
        self.assertAlmostEqual(err['negative'],float((rows[0]+rows[3])/2))
        self.assertAlmostEqual(err['positive'],float((rows[1:3].mean()+rows[4:8].mean())/2))
        self.assertAlmostEqual(err['mean'],float((err['negative']+err['positive'])/2))

    def test_export_authenticates_every_logical_tensor(self):
        with patch.object(fit,'NAMES',('layer',)),patch.object(fit,'SHAPE',(3,2)):
            orig=torch.ones((3,2),dtype=torch.bfloat16)
            proposal=orig+1
            weights={'layer.original':orig,'layer.proposal':proposal}
            layers={'layer':dict(original_sha256=fit.sha_tensor(orig),proposal_sha256=fit.sha_tensor(proposal))}
            pair=fit.verify_tensor_bank(weights,layers)['layer']
            self.assertTrue(torch.equal(pair[0],orig) and torch.equal(pair[1],proposal))
            bad=copy.deepcopy(weights);bad['layer.proposal'][2,1]=7
            for corrupt in (bad,{'layer.original':orig},dict(weights,garbage=orig)):
                with self.assertRaises(ValueError):
                    fit.verify_tensor_bank(corrupt,layers)


if __name__=='__main__':
    main()
