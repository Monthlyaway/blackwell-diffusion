from unittest import TestCase, main

import numpy as np
from scipy.linalg import sqrtm

from flux_dev_category_fid import category_weights, score_pair, weighted_fid
from search_fid_features import fid_terms


class CategoryFIDTests(TestCase):
    def test_weighted_sample_covariance(self):
        rng = np.random.default_rng(42)
        x, y = rng.normal(size=(13, 4)), rng.normal(size=(25, 4))
        weights = category_weights(['a']*3 + ['b']*10, {'a':10, 'b':10})
        self.assertAlmostEqual(weights[:3].sum(), .5)
        cov = np.cov(x, rowvar=False, aweights=weights)
        other = np.cov(y, rowvar=False)
        root = sqrtm(other)
        expected = (np.square(weights @ x - y.mean(axis=0)).sum() + np.trace(cov + other)
                    - 2 * np.trace(sqrtm(root @ cov @ root)))
        self.assertAlmostEqual(weighted_fid(x, y, weights)['fid'], expected, places=10)
        self.assertAlmostEqual(weighted_fid(x, y, np.ones(len(x))/len(x))['fid'],
                               fid_terms(x, y)['fid'], places=11)

    def test_reordering_and_ties(self):
        x = np.arange(48).reshape(8, 6)
        y = x[::-1] + 2
        categories = ['a']*6 + ['b']*2
        rows = [{'category':c} for c in categories]
        scores = score_pair({'unit':x, 'challenger':x}, y, rows, {'a':1, 'b':1})
        self.assertEqual(set(scores['winner'].values()), {'unit'})
        w = category_weights(categories, {'a':2, 'b':1})
        self.assertAlmostEqual(weighted_fid(x, y, w)['fid'], weighted_fid(x[::-1], y, w[::-1])['fid'])
        with self.assertRaises(ValueError):
            category_weights(categories, {'a':1})


if __name__ == '__main__':
    main()
