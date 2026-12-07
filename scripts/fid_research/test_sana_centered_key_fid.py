"""CPU regressions for shared measurements and independent K-direction switching."""
from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

import sana_centered_key_fid as testbed


class FollowupTests(unittest.TestCase):
    def test_fix_parent_v_including_zero(self):
        for v in testbed.V_VALUES:
            grid = {testbed.parent.label((k,v)): str((k,v)) for k in testbed.K_VALUES}
            sel = dict(gains=[.25,v],physical_sha256='old')
            points,ids = testbed.role_points(sel,{'centered_physical_sha256':grid})
            self.assertEqual(points['centered_half'], ('centered',(.5,v)))
            self.assertEqual(points['centered_full'], ('centered',(1.,v)))
            self.assertEqual(ids['parent'], 'old')

    def test_physical_cache_reuse_and_tie_order(self):
        ids = dict(parent='incumbent', centered_half='old_other', centered_full='fresh')
        known = {'incumbent':{'fid':5.},'old_other':{'fid':5.}}
        self.assertEqual(testbed.new_arms(testbed.ROLES,ids,known), ['centered_full'])
        known['fresh'] = {'fid':6.}
        self.assertEqual(testbed.choose(ids,known),'parent')
        ids.update(centered_half='novel',centered_full='novel')
        self.assertEqual(testbed.new_arms(testbed.ROLES,ids,known), ['centered_half'])

    def test_camera_ready_feature_proof_rejects_changed_score_or_bytes(self):
        report = dict(n=128,scores={'q':{'fid':2.}},feature_sha256={'q':'x'})
        testbed.matches(report,report.copy())
        with self.assertRaises(ValueError):
            testbed.matches(report,dict(report,feature_sha256={'q':'y'}))
        with self.assertRaises(ValueError):
            testbed.matches(report,dict(report,scores={'q':{'fid':1.98}}))

    def test_bank_switch_restores_common_weights_before_selecting_another_direction(self):
        calls = []
        class FakeBank:
            def __init__(self,name):
                self.name=name
            def set_gains(self,k,v):
                calls.append((self.name,k,v))
                return self.name+str(k)
        switch = testbed.SwitchWeights.__new__(testbed.SwitchWeights)
        switch.banks = {key:FakeBank(key) for key in ('centered','parent')}
        switch.current = None
        switch.points = {'p':('parent',(.5,1.)), 'c':('centered',(1.,1.))}
        switch.ids = {'p':'parent0.5','c':'centered1.0'}
        for role in ('p','c','c','p'):
            switch.activate(role)
        self.assertEqual(calls,[('parent',.5,1.),('parent',0.,0.),('centered',1.,1.),
                                ('centered',0.,0.),('parent',.5,1.)])

    def test_runner_scores_both_new_probes_or_reuses_all_aliases_without_generation(self):
        for aliases in (False,True):
            with self.subTest(aliases=aliases), tempfile.TemporaryDirectory() as tmp, ExitStack() as ctx:
                # retain() records canonical repo-relative feature paths.
                root = Path(tmp)
                ctx.enter_context(patch.object(testbed.parent,'ROOT',root))
                our,old = root/'ours',root/'prior'
                for out in (our,old):
                    out.mkdir()
                ctx.enter_context(patch.object(testbed,'OUT',our))
                ctx.enter_context(patch.object(testbed,'PARENT',old))
                testbed.record(our/'fid_protocol.json',{'go':True})
                testbed.record(old/'selection.json',{'done':True})
                v=.75
                a,b=('prior','prior') if aliases else ('half','full')
                contract = {'centered_physical_sha256':{testbed.parent.label((.5,v)):a,testbed.parent.label((1.,v)):b}}
                ref=np.array([[1.,2.],[3.,4.]])
                sel=dict(physical_sha256='prior',gains=[.25,v])
                def previous(*unused):
                    return sel,{'prior':{'fid':8.}}, {'prior':ref}, {'prior':{'sha256':'old'}}, ref, {}
                ctx.enter_context(patch.object(testbed,'parent_search',previous))
                ctx.enter_context(patch.object(testbed,'device_binding'))
                factory=ctx.enter_context(patch.object(testbed,'SwitchWeights'))
                def actual(folder,rows,new,impl,binding,deployment):
                    self.assertEqual(new,['centered_half','centered_full'])
                    return ({'reference':ref, 'centered_half':ref, 'centered_full':ref},
                        dict(run='measured',feature_sha256={a:a for a in new},scores={
                            'centered_half':{'fid':7.}, 'centered_full':{'fid':9.}}))
                queried=ctx.enter_context(patch.object(testbed.parent,'panel',side_effect=actual))
                result,_,_ = testbed.search_fid([None]*128,None,None,{},contract)
                self.assertEqual(result['winner'],'parent' if aliases else 'centered_half')
                self.assertEqual(result['new_images'],0 if aliases else 256)
                self.assertEqual(queried.call_count,int(not aliases))
                self.assertEqual(factory.call_count,int(not aliases))

    def test_parent_confirm_must_be_unopened_before_initial_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            testbed.record(root/'confirmation.json',{})
            with patch.object(testbed,'PARENT',root), patch.object(testbed,'OUT',root/'centered'):
                with self.assertRaisesRegex(ValueError,'frozen before'):
                    testbed.search_fid([],None,None,{},{})


if __name__=='__main__':
    unittest.main()
