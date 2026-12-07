import unittest

import numpy as np

from pixart_fid_cotangent import fid_cotangent
import sana_physical_head_math as geom
from verify_deployment_table import gaussian_fid


class AnchoredHead(unittest.TestCase):
    def test_background_rows_are_fixed_in_the_image_derivative(self):
        rng=np.random.default_rng(30)
        fixed, moving, target=[rng.normal(size=(n,5)) for n in (13,7,29)]
        pert=rng.normal(size=moving.shape)
        start, grad=fid_cotangent(np.vstack((fixed,moving)),target)
        self.assertAlmostEqual(start,gaussian_fid(np.vstack((fixed,moving)),target),places=11)
        h=1e-5
        fd=(gaussian_fid(np.vstack((fixed,moving+h*pert)),target)
             -gaussian_fid(np.vstack((fixed,moving-h*pert)),target))/(2*h)
        self.assertAlmostEqual(float(np.vdot(grad[-len(moving):],pert)),fd,places=8)

    def test_compressing_before_weight_contraction_preserves_the_physical_proposal(self):
        rng=np.random.default_rng(39)
        w=rng.normal(size=(5,13))
        basis=geom.row_basis(w)
        hidden=rng.normal(size=(40,13))
        adjoint=rng.normal(size=(5,40))
        coords=hidden@basis
        cov=coords.T@coords/len(coords)
        delta,_,_=geom.proposal(adjoint@hidden,basis,cov,.25)
        small,_,_=geom.proposal(adjoint@coords,np.eye(5),cov,.25)
        np.testing.assert_allclose(small@basis.T,delta,atol=1e-12)
        self.assertAlmostEqual(np.sqrt(np.mean(np.square(hidden@delta.T))),.25)


if __name__=='__main__':
    unittest.main()
