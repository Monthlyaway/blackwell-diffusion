"""CPU checks for physical K/V packing, realized FID selection, image recovery and timer boundaries."""
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import pixart_kv_fid_search as exp


class FakeDeployment:
    def __init__(self):
        self.time = 0.
        self.active = None
        self.rendered = []

    def activate(self, arm):
        self.time += 20.
        self.active = arm

    def image(self, arm, row):
        assert self.active == arm
        self.time += 1. if arm == exp.BASE else 2.
        self.rendered.append((arm,row['id']))
        value = row['seed']+(0 if arm=='keys' else 10)
        return Image.new('RGB',(1024,1024),(value,0,0))


class PixelScorer:
    def __init__(self, **kwargs):
        pass

    def fid_features(self, paths):
        x = np.zeros((len(paths),2048),dtype=np.float32)
        for i,p in enumerate(paths):
            with Image.open(p) as im:
                x[i,0] = float(im.getpixel((0,0))[0])
        return x


class TestKV(unittest.TestCase):
    def test_physical_weights(self):
        torch.set_num_threads(1)
        unit = torch.ones((1152,32), dtype=torch.bfloat16)
        orig = dict.fromkeys(exp.KV,unit)
        proposal = {k:unit*(5 if k.endswith('to_v') else 3) for k in exp.KV}
        packed, aliases, sig = exp.candidate_weights(orig,proposal)
        self.assertEqual(list(packed),list(exp.POINTS))
        self.assertEqual(aliases,{a:a for a in exp.POINTS})
        self.assertEqual(len(set(sig.values())),5)
        for name in exp.KV[:2]:
            is_value = name.endswith('to_v')
            for arm,gains in exp.POINTS.items():
                expect = exp.pack_up(unit*(1+gains[is_value]*(4 if is_value else 2)))
                self.assertTrue(torch.equal(packed[arm][name],expect))
        packed,aliases,sig = exp.candidate_weights(orig,orig)
        self.assertEqual(list(packed),[exp.BASE])
        chosen = exp.choice({'scores':{exp.BASE:{'fid':10.}}},aliases,sig)
        self.assertEqual((chosen['selected'],chosen['winner'],chosen['gains']), (exp.BASE,exp.BASE,[0.,0.]))

    def test_selection_receipts_and_timing(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)/'search'
            rows = []
            for i in range(13):
                p = Path(temp)/f'{i}.png'
                Image.new('RGB',(10,10),(i,0,0)).save(p)
                rows.append(dict(id=str(i),filename=str(i),seed=i,category='fixture',reference_image=str(p)))
            deploy = FakeDeployment()
            arms = list(exp.POINTS)
            with patch.object(exp,'score_precision',nullcontext), patch.object(exp,'ImageEvaluator',PixelScorer):
                _, measured = exp.measure(folder,rows,arms,'run',{},deploy)
            self.assertEqual(len(deploy.rendered),len(arms)*len(rows))
            frozen_banks,frozen = exp.measure(folder,rows,arms,'run',{})
            self.assertEqual(measured,frozen)
            self.assertAlmostEqual(frozen['scores'][exp.BASE]['fid'],100)
            selected = exp.choice(frozen,{a:a for a in arms},{a:str(i) for i,a in enumerate(arms)})
            self.assertEqual(selected['selected'],'keys')
            self.assertTrue(np.array_equal(frozen_banks['keys'],frozen_banks['reference']))
            (folder/'images/keys/0.png').write_bytes(b'interrupted')
            with self.assertRaisesRegex(ValueError,'Frozen search image'):
                exp.measure(folder,rows,arms,'run',{})
            with patch.object(exp,'score_precision',nullcontext), patch.object(exp,'ImageEvaluator',PixelScorer):
                _, recovered = exp.measure(folder,rows,arms,'run',{},deploy)
            self.assertEqual(measured,recovered)
            self.assertEqual(len(deploy.rendered),len(arms)*(len(rows)+1))
            with patch.object(exp,'exclusive'), patch.object(exp.torch.cuda,'synchronize'), \
                    patch.object(exp.time,'perf_counter',lambda:deploy.time):
                t = exp.benchmark(folder,deploy,rows,[exp.BASE,'keys'],'run')
            self.assertEqual(t,{exp.BASE:1.,'keys':2.})
            self.assertEqual(len(deploy.rendered),len(arms)*(len(rows)+1)+26)


if __name__=='__main__':
    unittest.main()
