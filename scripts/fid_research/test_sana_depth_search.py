"""CPU checks for SANA's measured FID gradients, line choices, and stable-image proofs."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import sana_depth_search as study


class DepthSearchTests(TestCase):
    def test_hadamard_gradient_uses_actual_endpoint_fid_and_holds_value_gain(self):
        anchor=(1.,1.,1.,1.,.75)
        true=np.array([2.,-3.,.75,1.])
        points=study.fit_points(anchor)
        fids={}
        for name, point in points.items():
            d=np.array(point[:4])-anchor[:4]
            fids[name]=float(100.+true@d+d@d)
            self.assertEqual(point[-1],anchor[-1])
        estimated,directions=study.gradient(fids)
        np.testing.assert_allclose(estimated,true,atol=1e-12)
        np.testing.assert_allclose(directions['grouped'],-true/3)
        self.assertEqual(directions['uniform'],[-1.]*4)
        line=study.line_points(anchor,directions)
        self.assertEqual(line['uniform_small'],[.875,.875,.875,.875,.75])
        np.testing.assert_allclose(line['grouped_large'][:4],1.-true/12)
        self.assertTrue(all(p[-1]==.75 for p in line.values()))

    def test_zero_mean_and_zero_gradient_short_circuit_each_direction(self):
        points=study.fit_points([0.]*5)
        loss={name:100.+point[0]-point[1] for name,point in points.items()}
        self.assertEqual(study.gradient(loss)[1],dict(grouped=[-1.,1.,0.,0.],uniform=[0.]*4))
        g,d=study.gradient({name:100. for name in points})
        self.assertEqual(g,[0.]*4)
        self.assertTrue(all(v==[0.]*4 for v in d.values()))
        with self.assertRaises(ValueError):
            study.gradient(dict(loss,h1_plus=np.nan))

    def test_line_selection_respects_family_winners_and_anchor_first_ties(self):
        fids=dict(anchor=7.,uniform_small=8.,uniform_large=6.,grouped_small=6.,grouped_large=7.)
        self.assertEqual(study.winners(fids),{'anchor':'anchor','uniform':'uniform_large','grouped':'grouped_small','global':'uniform_large'})
        self.assertTrue(all(k=='anchor' for k in study.winners(dict.fromkeys(fids,9.)).values()))

    def test_physical_hash_is_the_only_deduplication_key(self):
        points={'a':[1.,2.], 'b':[1.,2.0001], 'c':[1.,4.]}
        with patch.object(study.weights,'physical_hash', side_effect=lambda _,p:round(p[1])):
            phys,alias,arms=study.identities(points,None)
        self.assertEqual(set(phys.values()),{2,4})
        self.assertEqual(alias,dict(a='a',b='a',c='c'))
        self.assertEqual(arms,['a','c'])

    def test_repeat_requires_same_complete_image_and_immutable_seed(self):
        row={'id':'anchor','seed':719}
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            deployment=Mock()
            deployment.image.return_value=Image.new('RGB',(1024,1024),'red')
            original=study.stable_repeat(folder,row,'a',deployment)
            self.assertEqual(deployment.image.call_count,2)
            self.assertEqual(study.stable_repeat(folder,row,'a',None),original)
            with self.assertRaises(ValueError):
                study.stable_repeat(folder,dict(row,seed=1),'a',None)
            Image.new('RGB',(1024,1024),'blue').save(folder/'duplicate.png')
            with self.assertRaisesRegex(ValueError,'differ'):
                study.stable_repeat(folder,row,'a',None)

    def test_cpu_replay_uses_original_fid_precision_after_validating_features(self):
        def result(fid):
            return dict(fids={'anchor':fid},aliases={'anchor':'anchor'},
                        evidence=dict(run='r',feature_sha256='feature',scores={'anchor':{'fid':fid}}))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'selection.json'
            study.record(path,result(7.0),immutable=True)
            actual=study.reliable_scores(result(7.+1e-9),path)
            self.assertEqual(actual['fids']['anchor'],7.)
            with self.assertRaisesRegex(ValueError,'feature bank'):
                study.reliable_scores(result(7.01),path)

    def test_parent_gate_installs_baseline_when_fid400_does_not_improve(self):
        with TemporaryDirectory() as tmp, patch.object(study,'OUT',Path(tmp)):
            selection=dict(advance=False, roles={'selected':'k4_v0','baseline':'k0_v0'},gains=[1.,0.],
                           packed_sha256={'k0_v0':'base','k4_v0':'trained'},parent_completion_sha256='marker',
                           parent_receipts={},fid400={},seconds400={})
            with patch.object(study.previous,'freeze',return_value=selection), patch.object(study.weights,'physical_hash',return_value='base'):
                init=study.initialization([],[],{},None)
            self.assertEqual(init['anchor'],[0.]*5)
            self.assertEqual(init['physical_sha256'],'base')


if __name__=='__main__':
    main()
