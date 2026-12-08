import unittest

import numpy as np

import sana_terminal_channel_poll as study
from verify_sana_channel_poll import basis, independently_fit


class TerminalChannelPollTest(unittest.TestCase):
    def setUp(self):
        self.plan = study.read(study.OUT/'protocol.json')
        self.h = study.signed_basis(self.plan['permutation'],self.plan['walsh_masks'])

    def test_registered_directions(self):
        np.testing.assert_array_equal(self.h,basis(self.plan))
        np.testing.assert_array_equal(self.h.sum(1),np.zeros(4))
        np.testing.assert_array_equal(self.h@self.h.T,32*np.eye(4))
        with self.assertRaises(ValueError):
            study.signed_basis([0]*32,[1,2,4,8])
        with self.assertRaises((ValueError,RuntimeError)):
            study.signed_basis(list(range(32)),[1,2,4,4])

    def test_central_slopes_of_quadratic_and_projected_gradient(self):
        gradient = np.arange(32)/7 + 0.3*self.h[1]
        def f(a):
            return float(2.+gradient@a+0.2*np.square(a).sum())
        scores = {f'h{i}_{label}':f(sign*.25*v) for i,v in enumerate(self.h)
                  for label,sign in [('minus',-1),('plus',1)]}
        slopes, g, proposals = study.proposal(self.h,scores)
        np.testing.assert_allclose(slopes,self.h@gradient,atol=1e-12)
        np.testing.assert_allclose(g,self.h.T@self.h@gradient/32,atol=1e-12)
        measured = independently_fit(self.h,scores)
        np.testing.assert_allclose(g,measured[1],atol=1e-12)
        for k,r in zip(study.LABELS,study.RADII,strict=True):
            np.testing.assert_array_equal(proposals[k],measured[2][k])
            self.assertAlmostEqual(float(g@proposals[k]), -r*np.abs(g).sum())

    def test_zero_slope_and_ties(self):
        slopes,g,steps = study.proposal(self.h,dict.fromkeys(study.POLL,3.))
        for v in [slopes,g,*steps.values()]:
            self.assertFalse(v.any())
        scores = dict(stock=1.,scalar=1.,proposal_half=1.,proposal_quarter=1.)
        self.assertEqual(study.choose(scores),('proposal_quarter','stock'))
        scores['stock'] = 2.
        self.assertEqual(study.choose(scores),('proposal_quarter','scalar'))
        scores['proposal_half'] = .5
        self.assertEqual(study.choose(scores),('proposal_half','proposal_half'))
