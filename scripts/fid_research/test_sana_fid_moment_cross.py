"""Test exact crossed FID arithmetic and generated-moment variance attribution."""
from unittest import TestCase, main

import numpy as np

import sana_fid_moment_cross as study


class CrossedTests(TestCase):
    def test_rectangular_gram_matches_direct_fid_and_mean_terms(self):
        rng=np.random.default_rng(93)
        arms={n:rng.normal(size=(17,5)) for n in study.PAIR}
        y=rng.normal(size=(21,5))
        gs=[[1,3,4,5,9],[1,7,8,10,11]]
        rs=[[0,2,3,6,7,9,12],[3,4,8,10,13,14,19]]
        scores=study.grid(study.grams(arms,y),gs,rs)
        for j,(k,x) in enumerate(arms.items()):
            for i,g in enumerate(gs):
                for l,r in enumerate(rs):
                    expected=study.fid_terms(x[g],y[r])
                    np.testing.assert_allclose(scores[i,l,j],[expected['fid'],expected['mean_squared_distance']],rtol=1e-11,atol=1e-11)

    def test_components_orthogonal_even_when_mean_and_cov_cancel(self):
        g=np.arange(4)[:,None]-1.5
        r=np.array([-.5,.5])[None,:]
        interaction=4*g*r
        mean=4*g+2*r+interaction
        cov=-3*g-4*r+interaction
        total=mean+cov
        d=study.decomposition(np.stack([total,mean],axis=-1))
        e={k:v for k,v in zip(('generated','reference','interaction'),(g.var(),4*r.var(),4*interaction.var()))}
        for k,v in e.items():
            self.assertAlmostEqual(d['variance'][k],v)
            self.assertAlmostEqual(sum(d['term_components'][k].values()),v)
        self.assertAlmostEqual(d['conditional_reference_variance'],e['reference']+e['interaction'])
        self.assertLess(d['term_components']['generated']['twice_covariance'],0.)

    def test_freezing_candidate_covariance_preserves_subset_mean_dependence(self):
        rng=np.random.default_rng(22)
        x={k:rng.normal(size=(30,6)) for k in study.PAIR}
        y=rng.normal(size=(35,6))
        g=[list(range(i,i+12)) for i in range(5)]
        r=[list(range(j,j+14)) for j in range(4)]
        h=study.grams(x,y)
        cells=study.grid(h,g,r)
        full=study.grid(h,[list(range(30))],r)
        d=study.distribution(cells,list(x),full)
        mean_delta=cells[:,:,0,1]-cells[:,:,1,1]
        self.assertAlmostEqual(d['fixed_full_generated_covariance']['variance']['generated'],mean_delta.mean(1).var())
        self.assertAlmostEqual(d['fixed_full_generated_covariance']['variance']['interaction'],
                               np.mean((mean_delta-mean_delta.mean(1,keepdims=True)-mean_delta.mean(0,keepdims=True)+mean_delta.mean())**2))

    def test_draws_repeat_and_equalize_categories_for_unequal_pool_counts(self):
        rows=[dict(id=str(i),category=i%10) for i in range(128)]
        small=study.draws(rows,40,0)
        self.assertEqual(small,study.draws(rows,40,0))
        self.assertNotEqual(small,study.draws(rows,40,1))
        for a,b in zip(small,study.draws(rows,80,0),strict=True):
            self.assertTrue(set(a)<set(b))
            self.assertEqual(sorted(study.Counter(rows[i]['category'] for i in a).values()),[4]*10)


if __name__=='__main__':
    main()
