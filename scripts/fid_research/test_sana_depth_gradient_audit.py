"""CPU regressions of direct-FID slopes, singular feature derivatives and frozen panel comparisons."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

import sana_depth_gradient_audit as audit


def translation_fixture(n=20):
    rng=np.random.default_rng(43)
    y=rng.normal(size=(n,5))
    offset=np.array([.6,-.3,.25,.5,.4])
    x=y+offset
    shifts=np.eye(4,5)
    banks={'anchor':x}
    for j,h in enumerate(audit.search.H):
        d=h@shifts
        for sign,tag in ((1,'plus'),(-1,'minus')):
            banks[f'h{j}_{tag}']=x+sign*audit.search.RADIUS*d
    return banks,y,2*shifts@offset


class GradientAudit(TestCase):
    def test_hadamard_decomposition_uncertainty_curvature(self):
        banks,y,expected=translation_fixture()
        res=audit.fit_audit(banks,y,np.arange(len(y))%10)
        for k in ('scalar_slope','cotangent'):
            g=res['full']['band_gradient'][k]
            np.testing.assert_allclose(g['fid'],expected,atol=3e-12)
            np.testing.assert_allclose(g['mean_squared_distance'],expected,atol=3e-12)
            np.testing.assert_allclose(g['covariance_distance'],np.zeros(4),atol=3e-12)
        for row in res['full']['hadamard']:
            self.assertAlmostEqual(row['curvature']['fid'],2*audit.search.RADIUS**2*4,places=11)
            self.assertAlmostEqual(row['second_difference_over_h2']['fid'],8.,places=10)
        self.assertEqual(res['sensitivity']['scalar_slope']['fid']['deletion_sign_matches'],[10]*4)
        np.testing.assert_allclose(res['sensitivity']['scalar_slope']['fid']['delete_group_se'],np.zeros(4),atol=1e-12)
        self.assertAlmostEqual(res['scalar_vs_cotangent']['cosine'],1.)
        self.assertEqual(len(res['deleted']),10)

    def test_additional_rank_loss_has_distinct_one_sided_derivatives(self):
        y=np.array([[-1.,-2.],[2.,0.],[-1.,2.]])
        x=np.zeros_like(y)
        z=y.copy()
        g=audit.geometry(x,y)
        self.assertEqual(g['rank']['rank'],0)
        self.assertTrue(g['rank']['rank_below_ceiling'])
        r=audit.contraction(x,y,z,g,True)
        self.assertGreater(r['null_direction_nuclear_norm'],0.)
        self.assertAlmostEqual(r['cotangent']['fid'],0.)
        self.assertAlmostEqual(r['left_derivative'],-r['right_derivative'])
        check=r['continuous_steps'][-1]
        self.assertLess(abs(check['central_error']),1e-8)
        self.assertLess(abs(check['right_error']),1e-5)
        self.assertLess(abs(check['left_error']),1e-5)

    def test_structural_centering_null_direction_is_invisible(self):
        rng=np.random.default_rng(5090)
        x,y,z=rng.normal(size=(3,8,12))
        geom=audit.geometry(x,y)
        self.assertEqual(geom['rank']['rank'],7)
        r=audit.contraction(x,y,z,geom,True)
        self.assertLess(r['null_direction_nuclear_norm'],1e-13)
        self.assertLess(abs(r['continuous_steps'][-1]['central_error']),2e-7)

    def test_balanced_subsets_and_physical_rankings(self):
        rows=[{'id':f'p{i}','category':str(i%10)} for i in range(160)]
        picks=audit.subsets(rows)
        self.assertEqual(picks,audit.subsets(rows))
        for ids in picks:
            self.assertEqual(len(set(ids)),100)
            self.assertEqual(list(audit.Counter(rows[i]['category'] for i in ids).values()),[10]*10)
        y=np.random.default_rng(7).normal(size=(160,4))
        points={'anchor':[0.]*5,'grouped':[.25,0,0,0,0],'copy':[.25,0,0,0,0],'uniform':[-.25]*4+[0.]}
        aliases={'anchor':'anchor','grouped':'grouped','copy':'grouped','uniform':'uniform'}
        banks={k:y+1+np.asarray(p[:4]) for k,p in points.items()}
        line=audit.line_audit(banks,y,points,aliases,np.full(4,2.),picks)
        self.assertEqual(line['distinct_physical'],3)
        self.assertEqual(line['full']['agreement']['pair_order_matches'],3)
        self.assertEqual(line['full']['agreement']['non_anchor'],2)
        self.assertEqual(line['full']['actual_delta']['copy'],line['full']['actual_delta']['grouped'])
        self.assertAlmostEqual(line['full']['actual_delta']['grouped'],.5625)
        self.assertEqual(line['subset_sign_agreement_by_point']['grouped'],10)
        self.assertEqual([r['n'] for r in line['subsets']],[100]*10)
        with self.assertRaises(ValueError):
            audit.subsets(rows[:-1])

    def test_synthetic_stage_receipts_and_updated_report(self):
        banks,y,g=translation_fixture()
        fullf={k:audit.fid_terms(v,y)['fid'] for k,v in banks.items()}
        rows=[{'id':str(i),'category':str(i%10)} for i in range(160)]
        line_y=np.random.default_rng(6).normal(size=(160,5))
        points=audit.search.line_points([0.]*5,{'uniform':[-1.]*4,'grouped':[-.6,.8,.2,1.]})
        aliases={k:k for k in points}
        line_banks={k:line_y+1+np.pad(np.array(p[:4]),(0,1)) for k,p in points.items()}
        linef={k:audit.fid_terms(v,line_y)['fid'] for k,v in line_banks.items()}
        def fixture(stage,*args):
            if stage=='fit':
                return banks,y,dict(gradient=g.tolist(),fids=fullf),dict(distinct_physical=len(banks))
            return line_banks,line_y,dict(points=points,aliases=aliases,fids=linef,winners=audit.search.winners(linef)),dict(distinct_physical=5)
        with TemporaryDirectory() as tmp,patch.object(audit,'OUT',Path(tmp)),patch.object(audit,'source_banks',side_effect=fixture):
            plan=dict(groups=(np.arange(len(y))%10).tolist(),subset_indices=audit.subsets(rows))
            audit.record(audit.OUT/'protocol.json',plan)
            with patch.object(audit,'register',return_value=(rows[:20],rows,plan)):
                audit.execute('fit')
                self.assertIn('pending',(audit.OUT/'report.md').read_text())
                audit.execute('line')
                l=audit.read(audit.OUT/'line.json')
                self.assertEqual(l['fit_sha256'],audit.digest(audit.OUT/'fit.json'))
                self.assertIn('Transfer to the fixed line search',(audit.OUT/'report.md').read_text())
                changed=audit.read(audit.OUT/'fit.json')
                changed['full']['band_gradient']['scalar_slope']['fid'][0]+=1
                audit.record(audit.OUT/'fit.json',changed)
                with self.assertRaisesRegex(ValueError,'did not reproduce'):
                    audit.execute('line')


if __name__=='__main__':
    main()
