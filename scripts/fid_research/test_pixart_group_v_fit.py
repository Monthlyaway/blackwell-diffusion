"""Fit-time selection, physical identity and CPU-only replay checks for the two V contrasts."""
from contextlib import ExitStack, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import pixart_group_v_fit as fit


class GroupFit(unittest.TestCase):
    def test_group_rule_and_ties(self):
        self.assertEqual(fit.winner(dict(v_anchor=2.,high_decrease=2.,high_increase=2.)),fit.ANCHOR)
        self.assertEqual(fit.winner(dict(v_anchor=2.,high_decrease=1.,high_increase=1.)),fit.DOWN)
        self.assertEqual(fit.winner(dict(v_anchor=2.,high_decrease=1.5,high_increase=1.)),fit.UP)
        values=np.ones(28)
        group=fit.groups(values,values)
        self.assertEqual(group['low'],list(range(10)))
        self.assertEqual(group['high'],list(range(18,28)))
        np.testing.assert_allclose(group['mean_rank'],14.5)
        with self.assertRaises(ValueError):
            fit.groups(values,np.zeros(28))
        with self.assertRaises(ValueError):
            fit.winner({fit.ANCHOR:2.,fit.DOWN:np.nan,fit.UP:1.})

    def test_original_native_inputs_and_resume(self):
        torch.set_num_threads(2)
        with TemporaryDirectory(dir=fit.ROOT/'artifacts') as temp, ExitStack() as stack:
            original=fit.OUT
            out=Path(temp)
            (out/'design.json').write_bytes((original/'design.json').read_bytes())
            stack.enter_context(patch.object(fit,'OUT',out))
            implementation=fit.register()
            banks,physical,group=fit.weights()
            self.assertEqual(sorted(group['low']),[1,3,7,11])
            self.assertEqual(sorted(group['high']),[0,5,6,9])
            self.assertEqual(group['k'],4)
            self.assertEqual(len(set(physical.values())),5)
            for role,mult in [(fit.DOWN,-1),(fit.UP,1)]:
                changed=[k for k in fit.grid.KV if not torch.equal(banks[fit.ANCHOR][k],banks[role][k])]
                self.assertEqual(len(changed),8)
                for i in range(28):
                    direction=1 if i in group['high'] else (-1 if i in group['low'] else 0)
                    self.assertEqual(group['v_gains'][role][i],.375+mult*direction*.125)
            with np.load(fit.native.OUT/'fit_center_features.npz',allow_pickle=False) as previous:
                center=previous['features'].copy()
            class Deployment:
                calls=0
                def __init__(self,banks,mixed):
                    self.native=SimpleNamespace(transformer=object())
                    self.banks=banks
                def activate(self,arm):
                    assert arm in self.banks
                def image(self,arm,row):
                    Deployment.calls+=1
                    return Image.new('RGB',(1024,1024))
            runtime=stack.enter_context(patch.object(fit.native,'runtime'))
            stack.enter_context(patch.object(fit.grid,'Deployment',Deployment))
            stack.enter_context(patch.object(fit.native,'FixedPixArtDown',return_value=SimpleNamespace(enabled=nullcontext)))
            stack.enter_context(patch.object(fit.native,'ImageEvaluator',return_value=SimpleNamespace(fid_features=lambda paths:center)))
            stack.enter_context(patch.object(fit.grid,'score_precision',nullcontext))
            result=fit.fit()
            self.assertEqual(result['winner'],fit.ANCHOR)
            self.assertFalse(result['advance'])
            self.assertEqual((result['new_images'],result['reused_images'],result['real_n']),(80,40,2500))
            self.assertEqual(result['impl'],implementation)
            self.assertEqual(Deployment.calls,80)
            self.assertEqual(fit.fit(),result)
            self.assertEqual(Deployment.calls,80)
            self.assertEqual(runtime.call_count,1)
            next((out/'fit/images'/fit.UP).glob('*.png')).write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'image changed'):
                fit.fit()
            (out/'design.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'preregistered'):
                fit.register()


if __name__=='__main__':
    unittest.main()
