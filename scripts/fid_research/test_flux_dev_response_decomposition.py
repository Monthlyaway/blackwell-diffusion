"""Check physical-row FID response decomposition against a small feature-covariance implementation."""
import unittest

import numpy as np
from scipy.linalg import sqrtm

from flux_dev_response_decomposition import labels, stratified_permutations, permutation_null


def full_cov_terms(x,r):
    cx,cr=np.cov(x,rowvar=False),np.cov(r,rowvar=False)
    root=sqrtm(cr).real
    trace=np.trace(cx)+np.trace(cr)
    overlap=-2*np.sqrt(np.maximum(np.linalg.eigvalsh(root@cx@root),0)).sum()
    mean=np.square(x.mean(0)-r.mean(0)).sum()
    return np.array([mean,trace+overlap,trace,overlap,mean+trace+overlap])


class ResponseGeometryTest(unittest.TestCase):
    def test_all_components_both_directions(self):
        rng=np.random.default_rng(18)
        u,h=rng.normal(size=(2,13,4)); r=rng.normal(size=(20,4))
        result,_=labels(u,h,r)
        au,bh=full_cov_terms(u,r),full_cov_terms(h,r)
        for i in range(len(u)):
            a,b=u.copy(),h.copy(); a[i]=h[i]; b[i]=u[i]
            reference=len(u)/2*(full_cov_terms(a,r)-au+bh-full_cov_terms(b,r))
            np.testing.assert_allclose(reference,[result[k][i] for k in ('mean','covariance','trace','overlap','total')],atol=1e-8)

    def test_reference_translation_changes_only_mean(self):
        rng=np.random.default_rng(19)
        u,h=rng.normal(size=(2,12,5)); r=rng.normal(size=(18,5)); shift=np.arange(5)*.7
        initial,_=labels(u,h,r)
        moved,_=labels(u,h,r[::-1]+shift)
        np.testing.assert_allclose(moved['mean']-initial['mean'],-2*(h-u)@shift,atol=1e-10)
        np.testing.assert_allclose(initial['covariance'],moved['covariance'],atol=1e-9)
        np.testing.assert_array_equal(initial['trace'],moved['trace'])

    def test_swapping_endpoints_negates_symmetric_response(self):
        rng=np.random.default_rng(20)
        u,h=rng.normal(size=(2,9,19)); r=rng.normal(size=(11,19))
        a,_=labels(u,h,r); b,_=labels(h,u,r)
        for k in ('total','mean','covariance','trace','overlap'):
            np.testing.assert_allclose(a[k],-b[k],atol=1e-9)
        np.testing.assert_allclose(a['forward'],-b['reverse'],atol=1e-9)

    def test_permutation_strata(self):
        cats=np.array(['a','b','b','a','c','b','a','c'])
        perm=stratified_permutations(cats,199)
        for row in perm:
            np.testing.assert_array_equal(cats[row],cats)
            np.testing.assert_array_equal(np.sort(row),np.arange(8))
        labels=np.arange(8)-3.
        null=permutation_null(labels,labels,perm)
        self.assertLess(null['spearman_positive_tail'],.05)
        self.assertGreaterEqual(null['sign_accuracy_positive_tail'],null['spearman_positive_tail'])


if __name__=='__main__':
    unittest.main()
