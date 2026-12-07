"""CPU fixtures for terminal gate closure, authenticated reuse, interrupted rendering and final contrasts."""
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import flux_terminal_final5000 as study
import test_unified_sana_flux_final5000 as common_tests
from search_fid_features import fid_terms
from test_flux_dev_final5000 import FixtureCampaign


class FinalTests(unittest.TestCase):
    def test_reference_covariance_paired_contrasts_match_sample_space(self):
        rng=np.random.default_rng(8541)
        real=rng.normal(size=(80,5))
        banks={a:rng.normal(i*.1,1,size=real.shape) for i,a in enumerate(study.ARMS)}
        groups=np.arange(80)%10
        result=study.estimates(banks,real,groups)
        for a in ('static','unit','official'):
            r=result['contrasts']['terminal_minus_'+a]
            def difference(keep):
                return fid_terms(banks['terminal'][keep],real[keep])['fid']-fid_terms(banks[a][keep],real[keep])['fid']
            self.assertAlmostEqual(r['delta'],difference(slice(None)),places=10)
            np.testing.assert_allclose(r['delete_group_deltas'],[difference(groups!=i) for i in range(10)],atol=1e-11)
            self.assertLess(r['approximate_t95'][0],r['delta'])
            self.assertGreater(r['approximate_t95'][1],r['delta'])

    def test_closed_paths_never_consult_donor_or_generate(self):
        for why in ('closed_unit','measured'):
            with self.subTest(why=why), TemporaryDirectory() as temp, ExitStack() as stack:
                root=Path(temp)
                for f in ('protocol.json','implementation.json'):
                    study.save(root/f,{})
                stack.enter_context(patch.object(study,'OUT',root))
                stack.enter_context(patch.object(study,'register',return_value=([],[],{})))
                stack.enter_context(patch.object(study,'bind'))
                stack.enter_context(patch.object(study,'freeze',return_value=dict(advance=False,gate_status=why)))
                stack.enter_context(patch.object(study,'measure',side_effect=AssertionError('started closed final')))
                for stage in ('gate','run','verify'):
                    study.execute(stage)
                self.assertEqual(set(p.name for p in root.iterdir()),{'selection.json','completion.json','protocol.json','implementation.json'})
                r=study.read(root/'completion.json')
                self.assertEqual([r[k] for k in ('new_quality_images','reused_quality_images','new_timing_calls','n','status')],[0,0,0,0,'not_advanced'])

    def test_gate_recomputes_all_control_and_latency_comparisons_and_parent_hashes(self):
        with TemporaryDirectory() as tmp,ExitStack() as stack:
            root=Path(tmp)
            stack.enter_context(patch.object(study.panel,'OUT',root))
            stack.enter_context(patch.object(study.confirm,'FIT',root/'fit'))
            stack.enter_context(patch.object(study,'OUT',root/'final'))
            # Upstream evidence replay is covered by the fit/confirm tests. Exercise the final gate's separate checks.
            stack.enter_context(patch.object(study.fit,'execute'))
            stack.enter_context(patch.object(study.confirm,'run'))
            physical={a:a*4 for a in study.ARMS}
            spec=dict(static=[.96875,1.],checkpoint='native',custom_state='svd')
            for p in ('fit/selection.json','confirm_implementation.json','final/implementation.json','ordinary/latency.json'):
                study.save(root/p,{})
            sel=dict(implementation_sha256=study.digest(root/'confirm_implementation.json'),
                     fit_selection_sha256=study.digest(root/'fit/selection.json'),static=spec['static'],physical=physical['terminal'],selected=[1,1])
            def write_gate(status,advance,n,**fields):
                study.save(root/'confirm_selection.json',sel)
                study.save(root/'completion.json',dict(status=status,advance=advance,n=n,
                           confirm_selection_sha256=study.digest(root/'confirm_selection.json'),**fields))
            write_gate('closed_unit',False,0)
            self.assertFalse(study.freeze(spec)['advance'])
            sel['selected']=[.9375,1.]
            ex=dict(physical=physical,checkpoint_sha256=spec['checkpoint'],svd_fingerprint=spec['custom_state'])
            study.save(root/'ordinary/execution.json',ex)
            for value,time,expected in ((9.,1.,True),(10.,1.,False),(9.,1.05001,False)):
                scores={a:dict(fid=value if a=='terminal' else 10.) for a in study.ARMS}
                times={a:time if a=='terminal' else 1. for a in study.ARMS}
                lsha=study.digest(root/'ordinary/latency.json')
                study.save(root/'confirmation.json',dict(n=400,physical=physical,scores=scores,median_seconds=times,advance=expected,
                           latency_sha256=lsha))
                write_gate('measured',expected,400,confirmation_sha256=study.digest(root/'confirmation.json'),latency_sha256=lsha)
                self.assertEqual(study.freeze(spec)['advance'],expected)
            study.save(root/'ordinary/execution.json',dict(ex,svd_fingerprint='wrong'))
            with self.assertRaisesRegex(ValueError,'source'):
                study.freeze(spec)

    def test_promoted_waits_and_does_not_fall_back_to_duplicate_controls(self):
        with TemporaryDirectory() as temp,ExitStack() as stack:
            root=Path(temp)
            for f in ('protocol.json','implementation.json'):
                study.save(root/f,{})
            stack.enter_context(patch.object(study,'OUT',root))
            stack.enter_context(patch.object(study,'DONOR',root/'missing-donor'))
            stack.enter_context(patch.object(study,'register',return_value=([],[],{})))
            stack.enter_context(patch.object(study,'bind'))
            stack.enter_context(patch.object(study,'freeze',return_value=dict(advance=True)))
            study.execute('gate')
            with self.assertRaisesRegex(FileNotFoundError,'Awaiting compatible'):
                study.execute('run')
            self.assertTrue((root/'selection.json').exists())
            for f in ('source_route.json','ordinary','latency.json','completion.json'):
                self.assertFalse((root/f).exists())

    def test_promoted_exact_static_and_replaced_native_control(self):
        fixture=common_tests.UnifiedFinalTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.flux_prior(include_official=False)
        donor=study.unified.out('flux')
        common=study.unified.run('flux',True)
        with patch.object(study,'DONOR',donor):
            spec=self.spec(fixture,common['roles']['selected']['gains'])
            _,route=study.donor_data(fixture.rows,fixture.timed,spec)
            self.assertEqual(route['fresh'],['terminal'])
            self.assertEqual(route['reused'],dict(unit='custom_unit',official='official',static='selected'))
            _,different=study.donor_data(fixture.rows,fixture.timed,dict(spec,static=[.96875,1.]))
            self.assertEqual(different['fresh'],['terminal','static'])
            path=donor/'completion.json'
            common['roles']['official']['physical']['native_base']='replaced'
            study.save(path,common)
            with self.assertRaisesRegex(ValueError,'physical source'):
                study.donor_data(fixture.rows,fixture.timed,spec)

    @staticmethod
    def spec(fixture,static):
        design=study.read(study.panel.PARENT/'design.json')
        return dict(steps=4,resolution=1024,final_manifest_sha256=study.digest(fixture.manifest),static=static,
                    checkpoint=design['source']['official']['native_checkpoint_sha256'],custom_state=design['source']['custom']['state_fingerprint'],
                    scorer=design['feature_policy'],generation_tf32=design['generator_tf32'],reference_archive=fixture.archive)

    def test_full_two_fresh_arms_resume_and_replay(self):
        fixture=common_tests.UnifiedFinalTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        rows=[dict(r,category='fixture') for r in fixture.make_rows(0,20)]
        timed=[dict(r,category='fixture') for r in fixture.make_rows(40,13)]
        fixture.rows,fixture.timed=rows,timed
        study.save(fixture.manifest,rows)
        study.save(fixture.timing_manifest,timed)
        for r in rows+timed:
            (fixture.embeddings/(r['filename']+'.pt')).write_bytes(r['id'].encode())
        fixture.setup_flux()
        study.unified.run('flux',True)
        donor=study.unified.out('flux')
        directory=fixture.root/'terminal'
        spec=dict(self.spec(fixture,[.96875,1.]),groups_sha256=study.objhash(study.groups(rows).tolist()))
        physical={a:'physical-'+a for a in study.ARMS}
        selection=dict(selected=[.96875,1.],static=spec['static'],advance=True,physical=physical)
        for name in ('protocol','implementation'):
            study.save(directory/(name+'.json'),{})
        calls=Counter()
        failure=[('static',rows[5]['id'])]
        class Deployment:
            def __init__(self,*args):
                self.physical=physical
                self.custom=SimpleNamespace(evaluator=object.__new__(FixtureCampaign))
                for kind in ('custom','official'):
                    study.save(study.confirm.OUT/kind/'group_map.json',study.read(study.panel.PARENT/kind/'group_map.json'),immutable=True)
            def activate(self,arm):
                self.arm=arm
            def image(self,arm,row):
                assert arm==self.arm
                if failure==[(arm,row['id'])]:
                    raise RuntimeError('fixture interruption')
                calls[arm,row['id']]+=1
                return Image.new('RGB',(1024,1024),(row['seed']+study.ARMS.index(arm),0,0))
        # Restrict the synthetic output to its one informative coordinate for the eigensolver.
        gaussian=study.gaussian_scores
        def compact(banks,real,index):
            return gaussian({a:x[:,:1] for a,x in banks.items()},real[:,:1],index)
        with ExitStack() as stack:
            for obj,name,value in [(study,'OUT',directory),(study,'DONOR',donor),(study,'register',lambda:(rows,timed,spec)),
                (study,'bind',lambda _:None),(study,'freeze',lambda _:selection),(study,'gaussian_scores',compact),
                (study,'complete_references',lambda _:fixture.archive),(study.ordinary,'exclusive',lambda:None),
                (study.ordinary,'encode_manifest',lambda *args:None),(study.confirm,'Deployments',Deployment),
                (torch.cuda,'get_device_name',lambda:'fixture RTX 5090'),(torch.cuda,'get_device_capability',lambda:(12,0))]:
                stack.enter_context(patch.object(obj,name,value))
            study.execute('gate')
            with self.assertRaisesRegex(RuntimeError,'fixture interruption'):
                study.execute('run')
            self.assertFalse((directory/'completion.json').exists())
            failure.clear()
            study.execute('run')
            self.assertTrue(all(count==1 for count in calls.values()))
            self.assertEqual(sum(calls.values()),2*len(rows)+4*13)
            before=calls.copy()
            study.execute('verify')
            self.assertEqual(before,calls)
            report=study.read(directory/'confirmation.json')
            self.assertEqual(report['work']['reused_quality_images'],2*len(rows))
            self.assertEqual(report['work']['completed_attempts'],dict(quality=2*len(rows),warmup=12,timed=40))
            self.assertEqual(len(report['work']['unresolved_attempts']),1)
            self.assertEqual(set(report['contrasts']),{'terminal_minus_static','terminal_minus_unit','terminal_minus_official'})
            self.assertEqual((report['work']['fresh_warmup_calls'],report['work']['fresh_timed_calls']),(12,40))
            with self.subTest('corrupt fresh pixels fail CPU replay'):
                path=directory/'ordinary/quality/terminal/images/terminal/0.png'
                path.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError,'receipt changed'):
                    study.execute('verify')


if __name__=='__main__':
    unittest.main()
