import unittest

import numpy as np

from sana_mjhq_channel_optimizer import proposals


class ChannelProposals(unittest.TestCase):
    def test_noise_only_contrasts_collapse_to_uniform(self):
        rows = np.ones((120,32))
        v = np.tile([2.,-2.],16)
        rows[::2] += v
        rows[1::2] -= v
        plan = proposals(rows)
        self.assertEqual(plan['shrinkage'],0.)
        self.assertEqual(list(plan['arms']),['stock','uniform_0.25','uniform_0.5'])
        self.assertEqual(plan['roles']['shrunk_0.5'],'uniform_0.5')
        self.assertEqual(plan['arms']['uniform_0.5'],[-.5]*32)

    def test_repeated_nonuniform_gradient_retains_channel_signs(self):
        v = np.tile([2.,-1.],16)
        plan = proposals(np.tile(v,(120,1)))
        self.assertEqual(plan['shrinkage'],1.)
        self.assertEqual(plan['roles']['raw_0.25'],'shrunk_0.25')
        self.assertEqual(plan['arms']['shrunk_0.25'],(-.25*np.sign(v)).tolist())
        self.assertEqual(len(plan['arms']),5)

    def test_flat_joint_fid_needs_only_stock(self):
        plan = proposals(np.zeros((120,32)))
        self.assertEqual(set(plan['roles'].values()),{'stock'})
        self.assertEqual(plan['arms'],{'stock':[0.]*32})

    def test_nonfinite_gradient_rejected(self):
        rows = np.ones((120,32))
        rows[-1,0] = np.nan
        with self.assertRaises(ValueError):
            proposals(rows)
