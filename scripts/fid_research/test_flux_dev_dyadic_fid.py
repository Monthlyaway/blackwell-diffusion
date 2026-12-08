"""CPU checks for dyadic FID selection, a reused fit control, and a fresh paired confirmation."""
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

import flux_dev_dyadic_fid as study


class DyadicFIDTests(unittest.TestCase):
    def test_ties_and_gate(self):
        scores = {a:{'fid':8.} for a in study.states.ARMS}
        self.assertEqual(study.choose(scores),'unit')
        scores['m1']['fid'] = scores['m3']['fid'] = 7.
        self.assertEqual(study.choose(scores),'m1')
        with self.assertRaises(ValueError):
            study.choose({'unit':{'fid':1.}})
        scores = {a:scores[a] for a in ('unit','m3')}
        self.assertTrue(study.promote('m3',scores,{'unit':1.,'m3':1.05}))
        self.assertFalse(study.promote('m3',scores,{'unit':1.,'m3':1.05001}))
        scores['m3'] = scores['unit']
        self.assertFalse(study.promote('m3',scores,{'unit':1.,'m3':.99}))

    def test_fit_replay_and_independent_confirmation(self):
        cohorts = {s:[dict(id=f'{s}-{i}', category=f'group-{i%6}') for i in range(n)]
                   for s,n in (('search',128),('confirm',256))}
        gen = np.random.default_rng(113)
        refs = {s:gen.normal(size=(len(rows),24)).astype('f4') for s,rows in cohorts.items()}
        def historical(split,rows,spec):
            ref = refs[split]
            old = ref + .3
            return old, ref, dict(fid=study.fid_terms(old,ref)['fid'],feature_sha256='historical')
        def features(folder,rows,arms,run,scorer,live):
            ref = refs['search' if len(rows)==128 else 'confirm']
            offsets = {'unit':.29,'m1':.1,'m3':.02}
            bank = {a:ref+offsets[a] for a in arms}
            bank['reference'] = ref.copy()
            return bank, dict(scores={a:study.fid_terms(bank[a],ref) for a in arms},
                              feature_sha256={k:k+'-sha' for k in bank})
        def clock(folder,timed,arms,run,live):
            clockfile = folder/'latency.json'
            if not clockfile.exists():
                clockfile.write_text('{}')
            return dict(median_seconds={a:1. for a in arms})
        dep = Mock(fixed='e'*64)
        spec = dict(physical=dict(unit='u',m1='a',m3='b'),checkpoint_sha256='checkpoint',
                    layers=study.LAYERS,cohorts=dict(search={},confirm={}),scorer={},
                    uncertainty=dict(indices=study.floor.stratify(cohorts['confirm']).tolist()))
        with tempfile.TemporaryDirectory() as scratch, ExitStack() as ctx:
            root = Path(scratch)
            (root/'protocol.json').write_text('{}')
            (root/'implementation.json').write_text('{}')
            ctx.enter_context(patch.object(study,'OUT',root))
            ctx.enter_context(patch.object(study.floor,'historical',side_effect=historical))
            ctx.enter_context(patch.object(study.common,'features',side_effect=features))
            ctx.enter_context(patch.object(study.common,'clock_session',side_effect=clock))
            ctx.enter_context(patch.object(study.common,'cost',return_value={}))
            ctx.enter_context(patch.object(study.torch.cuda,'get_device_name',return_value='mock RTX 5090'))
            fit = study.phase('search',spec,cohorts,lambda:dep,False)
            self.assertEqual(fit['winner'],'m3')
            self.assertEqual(fit['fresh_roles'],['m1','m3'])
            self.assertEqual(fit['feature_sha256']['unit'],'historical')
            self.assertEqual(study.phase('search',spec,cohorts,None,True),fit)
            val = study.phase('confirm',spec,cohorts,lambda:dep,False,'m3')
            self.assertEqual(val['fresh_roles'],['unit','m3'])
            self.assertTrue(val['advance'])
            self.assertNotEqual(val['feature_sha256']['unit'],'historical')
            self.assertLess(val['repeat_fresh_minus_historical']['full']['difference'],0)
            self.assertEqual(study.phase('confirm',spec,cohorts,None,True,'m3'),val)
            self.assertEqual(dep.restore_and_check.call_count,2)
            report = root/'selection.json'
            result = json.loads(report.read_text())
            result['scores']['m1']['fid'] += .1
            report.write_text(json.dumps(result))
            with self.assertRaises(ValueError):
                study.phase('search',spec,cohorts,None,True)


if __name__ == '__main__':
    unittest.main()
