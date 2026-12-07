import unittest

import numpy as np

from fid_append_one import AppendOneFID
from verify_deployment_table import gaussian_fid


class AppendFIDTests(unittest.TestCase):
    def check(self, background,real,points):
        operator = AppendOneFID(background,real)
        direct = [gaussian_fid(np.vstack((background,p)),real) for p in points]
        np.testing.assert_allclose(operator.score(points),direct,rtol=0,atol=1e-10)

    def test_full_rank(self):
        rng=np.random.default_rng(9)
        self.check(rng.normal(size=(30,9)),rng.normal(size=(21,9)),rng.normal(size=(11,9)))

    def test_rank_deficient_and_new_direction(self):
        rng=np.random.default_rng(12)
        self.check(rng.normal(size=(4,21)),rng.normal(size=(17,21)),rng.normal(size=(5,21)))

    def test_identical_background_and_constant_reference(self):
        x=np.full((6,4),3.); r=np.full((5,4),-1.)
        self.check(x,r,np.stack((x[0],r[0],np.arange(4))))
