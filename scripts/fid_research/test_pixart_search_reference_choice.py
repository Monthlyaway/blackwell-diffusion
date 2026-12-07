"""CPU fixtures for six-arm FID selection, native confirmation bank reuse and timing."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import pixart_search_reference_choice as study


class ReferenceChoice(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.tmp = Path(stack.enter_context(TemporaryDirectory(dir=study.parent.ROOT/'artifacts')))
        self.out = self.tmp/'study'
        self.peer = self.tmp/'parent'
        stack.enter_context(patch.object(study, 'OUT', self.out))
        stack.enter_context(patch.object(study.parent, 'OUT', self.peer))
        self.spec = {'panels': {'confirm': {'manifest': 'rows'}}, 'scorer': 'fixture scorer'}
        self.rows = [dict(id=str(i),category=str(i%10)) for i in range(400)]
        self.hashes = {a:'hash-'+a for a in study.ELIGIBLE}
        self.winners = {study.LARGE:'terminal_1',study.MATCHED:'full_0'}
        self.packed = {a:{'fixture':a} for a in study.ELIGIBLE}
        self.source = dict(points={a:[0,0] for a in study.ELIGIBLE}, physical=self.hashes.copy(),
                           winners=self.winners.copy(),impl='registered',
                           selected_physical={k:self.hashes[a] for k,a in self.winners.items()})
        self.mock = lambda module,attr,**kw:stack.enter_context(patch.object(module,attr,**kw))
        self.mock(study,'embedding_receipt',return_value='emb')
        identity = {a:a for a in study.ELIGIBLE}
        self.mock(study.parent,'packed_weights',return_value=(self.packed,identity,self.hashes.copy()))
        self.runtime = self.mock(study.parent,'runtime')
        self.deploy = self.mock(study.grid,'Deployment')
        self.mock(study.fd,'verified_peer',side_effect=self.parent_banks)
        self.mock(study.poll,'borrowed_clock',side_effect=self.clock)
        self.measure = self.mock(study.grid,'measure',side_effect=self.new_bank)
        self.benchmark = self.mock(study.grid,'benchmark',side_effect=self.benchmark_fn)
        self.known = [study.BASE, study.CENTER, 'full_0', 'terminal_0']
        self.real = np.arange(400,dtype=np.float32)[:,None] / 400
        study.record(self.peer/'confirm/completion.json',{'parent':'ordinary'})
        study.record(self.peer/'confirm/execution.json',{'exec':'parent'})
        study.record(self.out/'selection.json',self.source)

    def parent_banks(self, stage, spec, rows, emb):
        self.assertEqual((stage,spec,rows,emb),('confirm',self.spec,self.rows,'emb'))
        banks = {a:self.real+study.ELIGIBLE.index(a) for a in self.known}
        banks['reference'] = self.real
        return banks, dict(n=400,feature_sha256={k:'archive-'+k for k in banks}), {
            self.hashes[a]:a for a in self.known}, self.peer/'confirm/completion.json'

    def clock(self, source, rows, physical):
        self.assertEqual(source, self.peer)
        if set(physical.values()) <= {self.hashes[a] for a in self.known}:
            return dict(scope='shared',seconds={k:1 for k in physical},new_warmup_calls=0,new_timed_calls=0)
        return None

    def new_bank(self, folder, rows, needed, run, scorer, deployment):
        self.assertEqual(needed,[study.LARGE])
        return {'reference':self.real.copy(),study.LARGE:self.real+1}, {
            'feature_sha256':{'reference':'refrepeat',study.LARGE:'newfeatures'}}

    def benchmark_fn(self,folder,deployment,rows,arms,run):
        study.record(folder/'latency.json',{'run':run,'arms':arms},immutable=True)
        return {a:1. for a in arms}

    def test_six_arm_order_includes_baseline_and_retains_ties(self):
        scores = {a:{'fid':float(i+1)} for i,a in enumerate(study.ELIGIBLE)}
        scores['full_0']['fid'] = 1
        self.assertEqual(study.best(scores),study.BASE)
        scores['full_1']['fid'] = 0.5
        self.assertEqual(study.best(scores),'full_1')
        del scores[study.BASE]
        with self.assertRaisesRegex(ValueError,'Six finite'):
            study.best(scores)

    def test_one_missing_weight_joint_timing_and_replay(self):
        out = study.confirm(self.spec,self.rows,self.source)
        self.assertEqual(out['generated_labels'],[study.LARGE])
        self.assertEqual(out['new_images'],400)
        self.assertEqual(out['timing']['new_timed_calls'],40)
        self.assertEqual(out['timing']['new_warmup_calls'],12)
        self.assertAlmostEqual(out['contrasts'][study.MATCHED]['full']['delta']['fid'],-3,places=6)
        self.assertEqual(out['sources'][study.MATCHED]['sha256'],'archive-full_0')
        self.assertEqual(study.confirm(self.spec,self.rows,self.source),out)
        self.runtime.assert_called_once()
        self.assertIsNone(self.measure.call_args.args[-1])

    def test_same_winner_reuses_all_and_zero_paired_delta(self):
        self.source['winners'][study.LARGE] = 'full_0'
        self.source['selected_physical'][study.LARGE] = self.hashes['full_0']
        study.record(self.out/'selection.json',self.source)
        out = study.confirm(self.spec,self.rows,self.source)
        self.assertEqual((out['new_images'],out['timing']['new_timed_calls']),(0,0))
        self.assertEqual(out['sources'][study.MATCHED],out['sources'][study.LARGE])
        self.assertEqual(out['contrasts'][study.MATCHED]['full']['delta']['fid'],0)
        self.runtime.assert_not_called()
        self.benchmark.assert_not_called()

    def test_missing_common_control_fails_before_gpu(self):
        self.known.remove(study.CENTER)
        with self.assertRaisesRegex(ValueError,'Only the missing'):
            study.confirm(self.spec,self.rows,self.source)
        self.runtime.assert_not_called()


if __name__ == '__main__':
    unittest.main()
