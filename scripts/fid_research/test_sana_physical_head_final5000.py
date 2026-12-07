"""CPU-only checks for the conditioned physical-head allocation and deployment."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import plot_sana_physical_head_final as reader
import sana_physical_head_final5000 as final


class FinalHead(unittest.TestCase):
    def test_physical_gate_is_strict_on_fid_inclusive_on_latency(self):
        sel = dict(winner='candidate',scores=dict(stock=175.,candidate=174.))
        def measured(score, seconds):
            delta = score-100.
            return dict(new_ordinary_pngs=800,scores={'stock':100.,'candidate':score},delta=delta,
                        median_seconds={'stock':1.,'candidate':seconds},latency_ratio=seconds,
                        promoted=delta < 0 and seconds <= 1.05)
        self.assertTrue(final.disposition(sel,measured(99.9,1.05))['promote'])
        self.assertEqual(final.disposition(sel,measured(100.,.8))['reason'],'fid400')
        self.assertEqual(final.disposition(sel,measured(99.9,1.051))['reason'],'latency400')
        hold = measured(99.9,.9)
        for kwargs in (dict(promoted=False),dict(delta=-.5),dict(new_ordinary_pngs=400),dict(latency_ratio=1.2)):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                final.disposition(sel,dict(hold,**kwargs))

    def test_closed_gate_does_not_allocate_gpu(self):
        choice = {'reason':'fid400','promote':False}
        with TemporaryDirectory() as d,patch.object(final,'OUT',Path(d)),patch.object(final,'prepare',return_value=([],{})), \
                patch.object(final,'gate',return_value=choice),patch.object(final,'Deployment',side_effect=AssertionError):
            (Path(d)/'decision.json').write_text('{}')
            final.run('gate')
            done = final.read(Path(d)/'completion.json')
            self.assertEqual((done['status'],done['new_images'],done['warmups'],done['timed']),('closed',0,0,0))

    def test_selection_is_applied_only_on_last_call_and_stock_can_be_restored(self):
        dep = final.Deployment.__new__(final.Deployment)
        dep.stock = torch.nn.Linear(1,1,bias=False)
        fitted = torch.nn.Linear(1,1,bias=False)
        with torch.no_grad():
            dep.stock.weight.fill_(1)
            fitted.weight.fill_(2)
        dep.wrapper = final.trained.geom.TerminalHead(dep.stock,fitted)
        dep.expected = {'candidate':final.trace(dict(head='new',stock='old'))}
        dep.pipe = SimpleNamespace(transformer=SimpleNamespace(proj_out=dep.stock))
        def generate(pipe, model, row, side, steps):
            return [float(pipe.transformer.proj_out(torch.ones((1,1))).item()) for _ in range(steps)]
        with patch.object(final.trained,'generate_one',side_effect=generate):
            for arm, want in [('stock',[1.]*20),('candidate',[1.]*19+[2.]),('stock',[1.]*20)]:
                dep.activate(arm)
                self.assertEqual(dep.image(arm,None),want)
            dep.restore()
            self.assertIs(dep.pipe.transformer.proj_out,dep.stock)
            self.assertEqual(dep.trace['calls'],20)

    def test_no_final_fid_or_timing_emitted_before_verification(self):
        with TemporaryDirectory() as d:
            folder = Path(d)/'sana'/final.OUT.name
            folder.mkdir(parents=True)
            (folder/'protocol.json').write_text('{}')
            (folder/'quality.json').write_text('{}')
            plot = SimpleNamespace(RESULTS=Path(d),rel=str)
            rows,paired,pending = [],[],[]
            self.assertIsNone(reader.collect(plot,None,rows,paired,pending,[]))
            self.assertEqual((rows,paired),([],[]))
            self.assertEqual(pending[0]['missing'],[str(folder/'verified.sha256')])

    def test_missing_head_call_is_rejected(self):
        dep = final.Deployment.__new__(final.Deployment)
        dep.active,dep.wrapper,dep.pipe = 'candidate',SimpleNamespace(calls=0),object()
        with patch.object(final.trained,'generate_one',return_value=None),self.assertRaises(ValueError):
            dep.image('candidate',None)


if __name__ == '__main__':
    unittest.main()
