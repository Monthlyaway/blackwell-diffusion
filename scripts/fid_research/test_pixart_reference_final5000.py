"""CPU checks for the reference-choice final gate, aliases, missing banks and full paired scoring."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pixart_reference_final5000 as final


class ReferenceFinal(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.tmp = Path(stack.enter_context(TemporaryDirectory(dir=final.parent.ROOT/'artifacts')))
        self.src = self.tmp/'choice'
        self.out = self.src/'final5000'
        self.mock = lambda mod, name, **kwargs:stack.enter_context(patch.object(mod,name,**kwargs))
        stack.enter_context(patch.object(final.choice,'OUT',self.src))
        stack.enter_context(patch.object(final,'OUT',self.out))
        self.h = {a:'hash-'+a for a in final.ROLES}
        self.fid = {a:float(i+1) for i,a in enumerate(final.ROLES)}
        self.time = {a:1. for a in final.ROLES}
        self.d = dict(advance=True,points={a:[i,i] for i,a in enumerate(final.ROLES)},physical=self.h,
                      roles={a:a for a in final.ROLES})
        self.rows = [dict(id=str(i),category=str(i%2)) for i in range(40)]
        self.ref = np.arange(40,dtype=np.float32)[:,None]/40
        self.plan = dict(final_manifest_sha256='fixture',labels_sha256='groups',references='real',
                         settings={'fixture':True},scorer={'mode':'fixture'})

    def test_speed_tie_quality_tie_and_duplicate(self):
        self.time[final.LARGE] = 1.05
        self.assertEqual(final.gate(self.h,self.fid,self.time),(True,[]))
        self.time[final.LARGE] += .00001
        self.assertFalse(final.gate(self.h,self.fid,self.time)[0])
        self.time[final.LARGE] = 1
        self.fid[final.LARGE] = self.fid[final.MATCHED]
        self.assertFalse(final.gate(self.h,self.fid,self.time)[0])
        self.h[final.LARGE] = self.h[final.BASE]
        self.assertEqual(final.gate(self.h,self.fid,self.time),(False,[final.BASE]))
        self.time[final.BASE] = np.nan
        with self.assertRaisesRegex(ValueError,'four valid'):
            final.gate(self.h,self.fid,self.time)

    def test_unresolved_and_failed_gate_independent_of_final_inputs(self):
        on_gpu = self.mock(final.parent,'runtime')
        with self.assertRaises(final.peer.Pending):
            final.select('implementation')
        clock = self.src/'timer.json'
        final.record(clock,{'seconds':self.time})
        timing = dict(path=str(clock.relative_to(final.parent.ROOT)),sha256=final.digest(clock),
                      session='same session',seconds=self.time)
        final.record(self.src/'selection.json',dict(points=self.d['points']))
        self.fid[final.LARGE] = 10
        conf = dict(status='measured',n=400,selection=final.digest(self.src/'selection.json'),roles=self.d['roles'],
                    physical=self.h,scores={a:{'fid':v} for a,v in self.fid.items()},timing=timing,reference_sha256='jpeg')
        final.record(self.src/'confirm/completion.json',conf)
        self.mock(final.parent,'load',return_value=({},dict(fit=[],confirm=[])))
        self.mock(final.choice,'register',return_value='choice')
        self.mock(final.choice,'select',return_value=final.read(self.src/'selection.json'))
        self.mock(final.choice,'confirm',return_value=conf)
        prior = self.mock(final,'prior_sources')
        d = final.select('implementation')
        self.assertFalse(d['advance'])
        final.evaluate(d)
        self.assertEqual(final.read(self.out/'completion.json')['new_images'],0)
        prior.assert_not_called()
        on_gpu.assert_not_called()

    def inputs(self,known):
        self.mock(final.peer,'register',return_value=(self.plan,{}, {},self.rows))
        self.mock(final.parent,'packed_weights',return_value=(self.d['points'],self.d['roles'],self.h))
        self.mock(final.parent,'runtime')
        self.mock(final.grid,'Deployment')
        self.mock(final.grid,'bind',return_value='version')
        self.mock(final.grid,'complete_references',return_value='real')
        self.mock(final,'prior_sources',side_effect=lambda *args:(
            {self.h[a]:(self.ref+i,dict(archive='peer-'+a)) for i,a in enumerate(final.ROLES) if a in known},
            self.ref,dict(archive='canonical'),{},None))
        fixture = self.tmp/'grid'
        full = self.tmp/'full'
        self.mock(final.grid,'OUT',new=fixture)
        self.mock(final.peer.full,'OUT',new=full)
        final.record(fixture/'protocol.json',{})
        final.record(full/'protocol.json',{'spec':{'grid_implementation':'version'}})
        final.record(self.out/'selection.json',self.d)
        def simulate(rows,needed,run,scorer,deploy):
            return {a:(self.ref+final.ROLES.index(a), dict(archive='fresh-'+a)) for a in needed}
        generate = self.mock(final,'new_banks',side_effect=simulate)
        def time_arms(out,deploy,rows,names,run):
            final.record(out/'latency.json',dict(run=run,names=names),immutable=True)
            return {a:self.time[a] for a in names}
        self.mock(final.grid,'benchmark',side_effect=time_arms)
        return generate

    def test_both_candidate_and_matched_control_fresh(self):
        generate = self.inputs([final.BASE,final.CENTER])
        final.evaluate(self.d)
        report = final.read(self.out/'confirmation.json')
        self.assertEqual(report['new_images'],2*len(self.rows))
        self.assertEqual(generate.call_args.args[1],[final.LARGE,final.MATCHED])
        self.assertEqual(len(report['deleted_scores']),10)
        self.assertEqual(set(report['timing']['seconds']),set(final.ROLES))
        self.assertTrue(report['contrasts'][final.MATCHED]['primary'])
        self.assertAlmostEqual(report['contrasts'][final.MATCHED]['delta'],-1,places=5)
        self.assertEqual(report['sources'][final.BASE]['archive'],'peer-'+final.BASE)
        final.evaluate(self.d)
        self.assertIsNone(generate.call_args.args[-1])
        self.assertEqual(final.read(self.out/'confirmation.json'),report)

    def test_matched_control_reuses_measured_trajectory(self):
        generate = self.inputs(final.CONTROLS)
        final.evaluate(self.d)
        self.assertEqual(generate.call_args.args[1],[final.LARGE])
        self.assertEqual(final.read(self.out/'completion.json')['new_images'],len(self.rows))


if __name__ == '__main__':
    unittest.main()
