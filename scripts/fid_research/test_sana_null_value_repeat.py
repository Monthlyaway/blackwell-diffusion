"""Check matched FID and energy comparisons, plus repeat isolation and interrupted-row recovery on CPU."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from pixart_kv_fid_search import row_images
import sana_null_value_repeat as study


class RepeatTest(unittest.TestCase):
    def test_direction_energy_decompositions_and_correlated_shifts(self):
        rng=np.random.default_rng(7)
        a={r:rng.normal(size=(7,10)) for r in study.ROLES}
        b={r:a[r]+rng.normal(size=(7,10)) for r in study.ROLES}
        z=study.feature_geometry(a,b)
        def I(x):
            return (x['both']-x['positive'])-(x['null']-x['parent'])
        for name, x, y in [('I',I(a),I(b)),('J',a['both']-a['parent'],b['both']-b['parent'])]:
            self.assertAlmostEqual(z[name]['average_energy'],(np.linalg.norm(x)**2+np.linalg.norm(y)**2)/2)
            self.assertAlmostEqual(z[name]['cross_dot'],np.sum(x*y))
            self.assertAlmostEqual(z[name]['half_squared_difference'],np.linalg.norm(y-x)**2/2)
        self.assertAlmostEqual(sum(z['per_arm_half_squared_difference'].values())+sum(z['signed_repeat_cross_terms'].values()),
                               np.linalg.norm(I(b)-I(a))**2/2)
        shared=rng.normal(size=(7,10))
        common=study.feature_geometry(a,{r:v+shared for r,v in a.items()})
        self.assertAlmostEqual(common['I']['half_squared_difference'],0.)
        self.assertGreater(common['sum_per_arm_repeat_energy'],0.)
        self.assertAlmostEqual(common['sum_signed_repeat_cross_terms'],-common['sum_per_arm_repeat_energy'])

    def test_mean_fids_and_fixed_winner_contrast(self):
        ref=np.random.default_rng(33).normal(size=(16,3))
        a={r:ref+d for r,d in zip(study.ROLES,[0.,1.,3.,4.],strict=True)}
        b={r:ref+d for r,d in zip(study.ROLES,[2.,3.,0.,4.],strict=True)}
        labels=np.tile(np.arange(8),2)
        q=study.quality(a,b,ref,labels)
        self.assertEqual(q['winners'],dict(first='parent',repeat='positive',mean_of_two_fids='parent'))
        self.assertAlmostEqual(q['fid128']['mean_of_two_fids']['parent'],6.)
        w=q['contrasts']['repeat_winner_minus_first_winner']
        for name,value in [('first',27.),('repeat',-12.),('mean_of_two_fids',7.5),('repeat_minus_first',-39.)]:
            self.assertAlmostEqual(w[name]['value'],value)
            np.testing.assert_allclose(w[name]['deleted'],[value]*8,atol=1e-12)
            self.assertLess(w[name]['se'],1e-12)
        self.assertEqual(set(q['ranks']['first']),set(study.ROLES))

    def test_fresh_calls_and_resume_match_actual_saved_rgb(self):
        rows=[dict(id=str(i),filename=str(i),seed=10+i) for i in (0,1)]
        class Dummy:
            def __init__(self,fail=False):
                self.fail=fail
            def activate(self,arm):
                self.arm=arm
            def image(self,arm,row):
                assert self.arm==arm
                if self.fail and (row['id'],arm)==('1','positive'):
                    raise RuntimeError('interrupt')
                return Image.new('RGB',(1024,1024),(23,study.ROLES.index(arm),100))
        with TemporaryDirectory() as td:
            root=Path(td)
            order=list(study.ROLES)
            origin=study.TracedDeployment(Dummy(True),root,'first')
            row_images(root,rows[0],order,'first',origin)
            with self.assertRaises(RuntimeError):
                row_images(root,rows[1],order,'first',origin)
            with self.assertRaises(ValueError):
                study.check_calls(root,rows,'first')
            retry=study.TracedDeployment(Dummy(),root,'first')
            for row in rows:
                row_images(root,row,order,'first',retry)
            result=study.check_calls(root,rows,'first')
            self.assertEqual((result['new_unique_images'],result['attempted_calls'],result['additional_attempts']),(8,11,3))
            self.assertEqual(len(result['session_logs_sha256']),2)
            with self.assertRaises(ValueError):
                row_images(root,rows[0],order,'foreign',None)
            Image.new('RGB',(1024,1024)).save(root/'images/both/1.png')
            with self.assertRaises(ValueError):
                study.check_calls(root,rows,'first')

    def test_real_prior_bindings_and_registered_new_order(self):
        spec=study.fid.read(study.OUT/'protocol.json')
        original=study.fid.read(study.first.OUT/'results.json')
        self.assertEqual(spec['first_sources'],original['sources'])
        self.assertEqual(spec['delete_group_by_id'],original['deletion']['id_to_group'])
        self.assertEqual(spec['registered_source_sha256'],study.fid.digest(Path(study.__file__)))
        self.assertEqual((len(spec['registered_order']),spec['new_images']),(128,512))
        self.assertGreater(spec['changed_relative_orders_of_three_previously_interleaved_arms'],0)
        self.assertTrue(all(sorted(seq)==sorted(study.ROLES) for seq in spec['registered_order'].values()))


if __name__=='__main__':
    unittest.main()
