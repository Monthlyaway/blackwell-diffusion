"""CPU coverage for the native V-arm selector, holdout and calibration state installation."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import sana_null_value_fid as study


class NullValueTest(unittest.TestCase):
    def test_selection_and_latency(self):
        scores = {a:{'fid':3.} for a in reversed(study.ROLES)}
        self.assertEqual(study.choose(scores), 'parent')
        scores['positive']['fid'] = scores['both']['fid'] = 2.
        self.assertEqual(study.choose(scores), 'positive')
        self.assertTrue(study.promotion('positive', {r:scores[r] for r in ('parent','positive')},
                                        {'parent':1., 'positive':1.05}))
        self.assertFalse(study.promotion('positive', {r:scores[r] for r in ('parent','positive')},
                                         {'parent':1., 'positive':1.051}))
        scores['null']['fid'] = np.nan
        with self.assertRaises(ValueError):
            study.choose(scores)

    def test_switch_checks_all_weights_and_restores_only_v(self):
        keys = ['block.k'] + list(study.fit.NAMES)
        states = {a:{n:torch.full((2,2), float(i if n in study.fit.NAMES else -1), dtype=torch.bfloat16)
                     for n in keys} for i,a in enumerate(study.ROLES)}
        class Base:
            def __init__(self, proposals, impl):
                self.targets = {n:t.clone() for n,t in states['parent'].items()}
                self.bound = self
                self.pipe = object()
            def activate(self, arm):
                if arm != 'k4_v0':
                    raise AssertionError('Incorrect frozen K state')
        with patch.object(study.parent, 'NativeSANA', Base):
            d = study.Deployment({}, {'physical_sha256':{}}, states, list(study.ROLES))
            for arm in ('both','null','parent','positive','parent'):
                d.activate(arm)
                self.assertTrue(all(torch.equal(t, states[arm][n]) for n,t in d.targets.items()))
            with self.assertRaises(ValueError):
                d.image('null', {})

    def test_holdout_and_selection_replay(self):
        for expected in ('parent','both'):
            with self.subTest(winner=expected), TemporaryDirectory() as temporary, ExitStack() as stack:
                root = Path(temporary)
                depth = root/'other'
                stack.enter_context(patch.object(study, 'OUT', root))
                stack.enter_context(patch.object(study.depth, 'OUT', depth))
                ids = {a:'physical-'+a for a in study.ROLES}
                rows = [{'id':i} for i in range(20)]
                ref = np.arange(60, dtype=np.float32).reshape(20,3)/30
                individual = {'parent':2., 'null':3., 'positive':2.5, 'both':1. if expected=='both' else 2.}
                scores = {a:{'fid':v} for a,v in individual.items()}
                spec = dict(physical_sha256=ids, parent_search_source=dict(score=scores['parent'],feature={'sha256':'abc'}))
                study.record(root/'fid_protocol.json', spec)
                stack.enter_context(patch.object(study, 'register', return_value=(rows,rows,{}, {},{},spec,ref)))
                calls = []
                def evaluate(stage, rows, arms, *args, **kwargs):
                    calls.append((stage, arms))
                    if stage == 'search':
                        return {'reference':ref}, dict(scores={a:scores[a] for a in arms}, n=len(rows))
                    winner = args[-1]
                    self.assertEqual(arms, list(dict.fromkeys(['parent', winner])))
                    return dict(n=len(rows), selected=winner, run='run', scores={a:scores[a] for a in arms},
                                selected_minus_parent={'delta':scores[winner]['fid']-2.}, advance=winner!='parent',
                                new_quality_images=len(rows)*len(arms), new_timing_calls=13*len(arms), latency_sha256='time')
                stack.enter_context(patch.object(study, 'evaluate', side_effect=evaluate))
                study.record(depth/'confirm400/execution.json', {})
                with self.assertRaises(ValueError):
                    study.execute('search')
                (depth/'confirm400/execution.json').unlink()
                study.execute('search')
                self.assertEqual(study.read(root/'selection.json')['selected'], expected)
                study.record(depth/'confirm400/execution.json', {})
                summary = study.execute('confirm')
                self.assertEqual(study.execute('verify'), summary)
                self.assertEqual(summary['new_quality_images'], len(rows)*(1 if expected=='parent' else 2))
                self.assertEqual(summary['advance'], expected!='parent')
                corrupted = study.read(root/'selection.json')
                corrupted['selected'] = 'null'
                study.record(root/'selection.json',corrupted)
                with self.assertRaises(ValueError):
                    study.execute('verify')


if __name__ == '__main__':
    unittest.main()
