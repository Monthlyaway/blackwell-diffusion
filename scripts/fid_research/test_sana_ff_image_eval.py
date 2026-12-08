"""CPU regressions for SANA FF-UP image objective comparisons and fixed-deployment dispatch."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import sana_ff_image_eval as fit
import sana_ff_image_eval_ordinary as ordinary
from search_fid_features import fid_terms


class Native(torch.nn.Module):
    def __init__(self, up):
        super().__init__()
        self.up = up.clone()
        self.m = SimpleNamespace(loadDict=self.install)

    def install(self,state,partial):
        if set(state)!={fit.prior.KEY} or not partial:
            raise ValueError('Bad partial installation')
        self.up = state[fit.prior.KEY].clone()

    def forward(self,x):
        return x+self.up


def fake_image(pipe,_model,_row,resolution,steps):
    if (resolution,steps)!=(1024,20):
        raise ValueError('Wrong test settings')
    x = torch.tensor(0)
    for _ in range(steps):
        x = pipe.transformer.transformer_blocks[0](x)
    return int(x)


class Evaluation(unittest.TestCase):
    def test_each_result_must_beat_both_controls_strictly(self):
        weights = {k:{'words':k} for k in fit.FIT_ARMS}
        aliases = fit.physical_aliases(weights)
        base = dict(stock=30.,teacher=20.,half=20.1,full=20.)
        self.assertEqual(fit.choose(base,aliases),('teacher',False))
        self.assertEqual(fit.choose(dict(base,half=19.,full=19.),aliases),('half',True))
        self.assertEqual(fit.choose(dict(base,stock=19.9,full=19.9),aliases),('stock',False))

    def test_physical_alias_controls_and_siblings(self):
        aliases = fit.physical_aliases(dict((k,{'words':v}) for k,v in zip(fit.FIT_ARMS,'ABBA')))
        self.assertEqual(aliases,dict(stock='stock',teacher='teacher',half='teacher',full='stock'))
        values = dict(stock=8.,teacher=9.,half=9.,full=8.)
        self.assertEqual(fit.choose(values,aliases),('stock',False))
        with self.assertRaises(ValueError):
            fit.choose(dict(values,half=7.),aliases)

    def test_group_scores_and_uncertainty(self):
        rng = np.random.default_rng(5)
        labels = np.repeat(np.arange(10),4)
        real = rng.normal(size=(40,15))
        banks = dict(teacher=real+.03,stock=real+.07,gradient=real+rng.normal(scale=.09,size=real.shape))
        scores,deleted = fit.scores_and_deletions(banks,real,labels)
        for i in range(10):
            idx = labels!=i
            for a in banks:
                self.assertAlmostEqual(deleted[i][a],fid_terms(banks[a][idx],real[idx])['fid'],places=10)
        p = fit.contrast(scores,deleted,'gradient','teacher')
        self.assertAlmostEqual(p['delta'],scores['gradient']-scores['teacher'])
        self.assertAlmostEqual(p['se'],np.std(p['deleted'],ddof=1)*9/np.sqrt(10))

    def test_ordinary_gate(self):
        s = dict(stock=11.,teacher=10.,gradient=9.)
        self.assertTrue(ordinary.disposition(s,1.05))
        self.assertFalse(ordinary.disposition(s,1.05001))
        self.assertFalse(ordinary.disposition(dict(s,gradient=10.),1.))
        self.assertFalse(ordinary.disposition(dict(s,stock=8.),1.))

    def test_two_independent_handles_and_rotation(self):
        deployment = object.__new__(ordinary.Deployment)
        deployment.stock,alternate = Native(torch.tensor(1)),Native(torch.tensor(7))
        deployment.switch = fit.prior.TerminalNative(deployment.stock,alternate)
        deployment.ups = dict(stock=torch.tensor(1),teacher=torch.tensor(7),gradient=torch.tensor(35))
        deployment.weights = deployment.ups
        deployment.loaded = 'teacher'
        deployment.pipe = SimpleNamespace(transformer=SimpleNamespace(transformer_blocks=[deployment.stock]),
            scheduler=SimpleNamespace(timesteps=range(20),step_index=20),guidance_scale=4.5)
        with patch.object(ordinary.cap,'generate_one',side_effect=fake_image):
            for arm in ('stock','teacher','gradient','teacher','stock','gradient'):
                deployment.activate(arm)
                actual = deployment.observed_image(arm,{})
                deployment.check(arm)
                self.assertEqual(actual,19+deployment.ups[arm])
                self.assertEqual(deployment.stock.up,1)
                self.assertEqual(len(alternate._forward_pre_hooks),0)

    def test_resume_after_uncommitted_image(self):
        # A single missing receipt must produce a new PNG; existing receipts are never mixed or overwritten.
        rows = [dict(id=k,filename=k,seed=i) for i,k in enumerate(('r0','r1'))]
        train = dict(id='train',filename='train',seed=1)
        weights = {k:{'words':k} for k in fit.ORDINARY}
        events = []
        class Fake:
            def __init__(self,w):
                self.weights = w
            def activate(self,arm):
                self.arm = arm
            def observed_image(self,arm,r):
                events.append((arm,r['id']))
                return Image.new('RGB',(1024,1024),color=len(events))
            def check(self,arm):
                assert self.arm==arm
        def evidence(live,arm,r,spec,run):
            return dict(run=run,arm=arm,id=r['id'],seed=r['seed'],physical=live.weights[arm],source_mode='fma',
                        changed_ff_words=1,trace=dict(native_calls=20,mode='fma',exact=dict.fromkeys(
                        ('gemm','gate','cfg','solver','rgb'),True)))
        with TemporaryDirectory() as td:
            folder = Path(td)
            fit.freeze(folder/'train120.json',[train])
            fit.freeze(folder/'smoke.json',{'mode':'fma'})
            with patch.object(ordinary,'OUT',folder),patch.object(ordinary,'LOCAL',folder/'images'), \
                 patch.object(ordinary.cap,'OUT',folder),patch.object(ordinary.prior,'OUT',folder), \
                 patch.object(ordinary,'probe',side_effect=evidence),patch.object(ordinary,'Deployment',Fake), \
                 patch.object(ordinary.prior,'embedding',return_value='mock'):
                ordinary.quality(rows,weights,'test_run',{},replay=False)
                self.assertEqual(len(events),6)
                ordinary.quality(rows,weights,'test_run',{},replay=True)
                self.assertEqual(len(events),6)
                p,m = ordinary.row_paths(rows[0],'stock')
                (folder/'ordinary/generated.json').unlink()
                m.unlink()
                p.write_bytes(b'incomplete file')
                ordinary.quality(rows,weights,'test_run',{},replay=False)
                self.assertEqual(events[6:], [('stock','r0')])
                self.assertEqual(fit.read(m)['png'],fit.digest(p))
                p.write_bytes(b'bad completed PNG')
                with self.assertRaises(ValueError):
                    ordinary.quality(rows,weights,'test_run',{},replay=True)

    def test_closed_fit_never_touches_holdout_or_gpu(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            selection = fit.freeze(root/'selection.json',dict(advance=False,winner='teacher'))
            with patch.object(ordinary,'OUT',root),patch.object(ordinary,'prepare',side_effect=AssertionError), \
                 patch.object(ordinary,'Deployment',side_effect=AssertionError):
                for stage in ('quality400','clock400','score400','verify400'):
                    ordinary.run(stage,selection,{})
                self.assertEqual(fit.read(root/'confirmation.json'),fit.read(root/'eval_verified.json'))
                self.assertEqual(fit.read(root/'confirmation.json')['new_ordinary_pngs'],0)
                self.assertFalse((root/'ordinary/run.json').exists())

    def test_reject_unmatched_or_bad_clocks(self):
        rows = [dict(id=str(i)) for i in range(13)]
        arms = ordinary.BLOCKS['gradient_vs_teacher']
        base = dict(block='gradient_vs_teacher',run='r',ids=[r['id'] for r in rows],
                    order=[list(arms if i%2==0 else arms[::-1]) for i in range(13)],resident_modules=2,
                    warmup={a:[1.]*3 for a in arms},measured={a:[1.]*10 for a in arms},
                    rgb={a:['0'*64]*13 for a in arms},median_seconds={a:1. for a in arms},ratio=1.)
        ordinary.validate_clock(base['block'],base,rows,'r')
        for bad in (dict(base,ratio=0.9),dict(base,order=[list(arms)]*13),
                    dict(base,measured=dict(teacher=[1.]*10,gradient=[float('nan')]*10))):
            with self.assertRaises(ValueError):
                ordinary.validate_clock(base['block'],bad,rows,'r')


if __name__=='__main__':
    unittest.main()
