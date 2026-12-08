from itertools import permutations
import unittest

import numpy as np

from flux_padding_route_geometry import check_tokens, decompose, high, summarize


class PaddingGeometry(unittest.TestCase):
    def test_average_of_all_replacement_orders_and_offset_cancels(self):
        a=(.35,np.array([3.,-4.]),np.array([2.,2.]))
        b=(.11,np.array([-2.,1.]),np.array([1.,5.]))
        bias=np.array([-3.,.9])
        def score(row):
            f,c,p=row
            return f*c+(1-f)*p+bias
        paths=[]
        for order in permutations(range(3)):
            inputs=list(a)
            changes=np.empty((2,3))
            for i in order:
                before=score(inputs)
                inputs[i]=b[i]
                changes[:,i]=score(inputs)-before
            paths.append(changes)
        result=decompose(a,b)
        np.testing.assert_allclose(result,np.mean(paths,axis=0),atol=1e-14)
        np.testing.assert_allclose(result.sum(1),score(b)-score(a),atol=1e-14)
        np.testing.assert_allclose(decompose(b,a),-result)

    def test_padding_and_eos_are_classified_by_real_token_mask(self):
        ids=np.array([43,19,1,0,0])
        mask=np.array([1,1,1,0,0])
        self.assertEqual(check_tokens(ids,mask,[43,19,1],1,0),3)
        for changed in ([0,1,1,1,0],[1]*5):
            with self.assertRaises(ValueError):
                check_tokens(ids,np.array(changed),[43,19,1],1,0)
        with self.assertRaises(ValueError):
            check_tokens(ids,mask,[43,19,8,1],1,0)
        self.assertEqual(check_tokens(np.array([43,1]),np.ones(2),[43,19,1],1,0),2)

    def test_opposite_tie_conventions_and_switched_strata(self):
        margins=np.array([[0.,-1.],[-1.,0.],[0.,1.],[1.,0.]])
        parts=np.stack((np.diff(margins,axis=1)[:,0],np.zeros(4),np.zeros(4)),axis=1)
        lengths=np.array([1,2,3,4])
        self.assertTrue(np.array_equal(high('expected_logit',margins[:,1]),[False,False,True,False]))
        for name in ('expected_logit','t5_cost'):
            stats=summarize(name,margins,parts,lengths)
            self.assertEqual(stats['exact_zero_counts'],[2,2])
            self.assertEqual(stats['groups']['unit_to_high']['n'],1)
            self.assertEqual(stats['groups']['high_to_unit']['n'],1)
            self.assertEqual(stats['groups']['switched']['terms']['active_fraction']['crosses_original_threshold_alone'],2)
            self.assertIsNone(stats['length_spearman']['pad_mean']['signed'])

    def test_structural_missingness_preserves_total_and_mass(self):
        margins=np.array([[1.,2.],[1.,-1.],[-1.,1.]])
        parts=np.array([[np.nan]*3,[0.,0.,-2.],[0.,1.,1.]])
        masses=np.array([[3.,-2.],[1.,-3.],[0.,2.]])
        stats=summarize('expected_logit',margins,parts,np.array([300,10,20]),masses)
        self.assertEqual(stats['groups']['all']['three_term_n'],2)
        self.assertEqual(stats['groups']['all']['truncated_256'],1)
        self.assertEqual(stats['groups']['stable']['masses']['pad']['mean'],-2.)
        self.assertNotIn('terms',stats['groups']['stable'])


if __name__=='__main__':
    unittest.main()
