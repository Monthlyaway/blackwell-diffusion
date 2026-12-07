"""CPU checks for exact physical interventions, replay identity and held-out paired FID."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import pixart_reround_fid as runner


class ReroundingFIDTests(unittest.TestCase):
    def test_argmin_and_ties_use_measured_fit_fid_only(self):
        for values,expected in [((2.,3.,1.),'joint'),((3.,1.,1.),'fixed'),((1.,1.,1.),'baseline')]:
            self.assertEqual(runner.choose({k:{'fid':v} for k,v in zip(runner.ORDER,values,strict=True)}),expected)
        for bad in ({'baseline':{'fid':1.}},dict(baseline={'fid':1.},fixed={'fid':0.},joint={'fid':float('nan')})):
            with self.assertRaises(ValueError):
                runner.choose(bad)

    def test_latin_category_omissions_and_frozen_winner_contrast(self):
        rows=[dict(category=str(c),id=f'{c}_{j}') for c in range(10) for j in range(16)]
        labels=runner.balanced_groups(rows,8)
        for g in range(8):
            self.assertEqual(sorted(runner.Counter(row['category'] for row,group in zip(rows,labels) if group==g).values()),[2]*10)
        shuffled=rows[::-1]
        np.testing.assert_array_equal(runner.balanced_groups(shuffled,8),labels[::-1])
        rng=np.random.default_rng(34)
        real=rng.normal(size=(160,4))
        banks={a:real+rng.normal(size=real.shape)*factor for a,factor in zip(runner.ORDER,(2.,.6,.04),strict=True)}
        res=runner.development(banks,real,labels,'fixed')
        self.assertEqual(res['contrasts']['selected_minus_baseline']['candidate'],'fixed')
        for key,a,b in [('joint_minus_fixed','joint','fixed'),('selected_minus_baseline','fixed','baseline')]:
            d=[]
            for keep in [slice(None),*(labels!=j for j in range(8))]:
                def fid(x):
                    x=x[keep]; r=real[keep]
                    mu=x.mean(0); mr=r.mean(0)
                    cr=np.cov(r.T); cx=np.cov(x.T)
                    v,Q=np.linalg.eigh(cr); rt=(Q*np.sqrt(v))@Q.T
                    return ((mu-mr)**2).sum()+np.trace(cr)+np.trace(cx)-2*np.sqrt(np.linalg.eigvalsh(rt@cx@rt)).sum()
                d.append(fid(banks[a])-fid(banks[b]))
            c=res['contrasts'][key]
            self.assertAlmostEqual(c['fid_delta'],d[0])
            np.testing.assert_allclose(c['delete_group_deltas'],d[1:])
            width=float(runner.t.ppf(.975,7)*np.std(d[1:])*np.sqrt(7))
            np.testing.assert_allclose(c['approximate_t95'],[d[0]-width,d[0]+width])
        alias=runner.development(banks,real,labels,'baseline')['contrasts']['selected_minus_baseline']
        self.assertEqual(alias['approximate_t95'],[0.,0.])

    def test_deployment_swaps_joint_codes_and_restores_after_exception(self):
        a,b=torch.tensor([[1,2]],dtype=torch.int8),torch.tensor([[2,2]],dtype=torch.int8)
        x=runner.Replay.__new__(runner.Replay)
        x.native=SimpleNamespace(qweight=a.clone()); x.original=a; x.joint=b
        x.pipe=object(); x.evaluator=object(); x.physical={'baseline':(a,0),'fixed':(a,1),'joint':(b,1)}
        cb=lambda p,c,s,e:(x.native.qweight.clone(),s)
        with patch.object(runner.scale,'replay_scales',side_effect=cb):
            for arm in runner.ORDER:
                before=x.native.qweight.clone()
                live,scale=x.image(arm,{})
                self.assertTrue(torch.equal(live,b if arm=='joint' else a))
                self.assertEqual(scale,int(arm!='baseline'))
                self.assertTrue(torch.equal(before,x.native.qweight))
        with patch.object(runner.scale,'replay_scales',side_effect=RuntimeError('failure')), self.assertRaises(RuntimeError):
            x.image('joint',{})
        self.assertTrue(torch.equal(x.native.qweight,a))

    def test_replay_receipts_protect_frozen_seed_images_and_features(self):
        from contextlib import nullcontext
        with TemporaryDirectory() as tmp,ExitStack() as ctx:
            root=Path(tmp)
            ctx.enter_context(patch.object(runner,'OUT',root/'output'))
            ctx.enter_context(patch.object(runner.prior,'PREFIXES',root/'parent'))
            ctx.enter_context(patch.object(runner,'decoded_rgb_uint8',side_effect=lambda t:t.numpy()))
            ctx.enter_context(patch.object(runner.scale,'score_precision',side_effect=nullcontext))
            folder=runner.prior.PREFIXES/'capture'
            folder.mkdir(parents=True)
            rgb=np.full((1024,1024,3),42,dtype=np.uint8)
            original=Image.fromarray(rgb)
            original.save(folder/'r.png')
            cap=folder/'r.pt'
            runner.save_tensors(cap,dict(decoded=torch.from_numpy(rgb[None])))
            original_feature=torch.ones(2048)
            runner.save_tensors(folder/'r.baseline.pt',dict(feature=original_feature))
            src=dict(original_png_sha256=runner.digest(folder/'r.png'),capture_sha256=runner.digest(cap),
                     original_feature_sha256=runner.digest(folder/'r.baseline.pt'))
            class Fake:
                def __init__(self):
                    self.evaluator=SimpleNamespace(fid_features=lambda files:np.full((1,2048),2. if 'fixed' in str(files[0]) else 3.,np.float32))
                def image(self,arm,c):
                    n={'baseline':1,'fixed':2,'joint':3}[arm]
                    return original,np.full(2048,n,np.float32)
            args=('development160',dict(id='r1',seed=32,filename='r'),src,{'physical':{}},'unittest')
            generated,h=runner.row_features(*args,Fake())
            reused,h2=runner.row_features(*args,None)
            self.assertEqual(h,h2)
            for k in runner.ORDER:
                np.testing.assert_array_equal(generated[k],reused[k])
            with self.assertRaises(ValueError):
                runner.row_features(args[0],dict(args[1],seed=9999),*args[2:],None)
            (runner.OUT/'development160/images/fixed/r.png').write_bytes(b'changed')
            with self.assertRaises(ValueError):
                runner.row_features(*args,None)

    def test_fit_is_published_before_dev_and_cpu_verify_never_creates_a_deployment(self):
        with TemporaryDirectory() as tmp, ExitStack() as ctx:
            root=Path(tmp)
            ctx.enter_context(patch.object(runner,'OUT',root))
            runner.record(root/'protocol.json',{})
            rows=[dict(id=str(i),category=str(i//16)) for i in range(160)]
            rng=np.random.default_rng(11)
            fit=rng.normal(size=(100,4)); dev=rng.normal(size=(160,4))
            ctx.enter_context(patch.object(runner,'prepare',return_value=({'fit100':(rows[:100],fit),'development160':(rows,dev)},
                    {'fit100':{},'development160':{}},{},{})))
            create=ctx.enter_context(patch.object(runner,'Replay',return_value=object()))
            def measure(name,data,source,spec,engine,selection):
                if name=='development160':
                    self.assertEqual(selection,runner.digest(root/'fit.json'))
                runner.record(root/name/'execution.json',{'selection':selection},immutable=True)
                x=data[1]
                banks={'baseline':x+2.,'fixed':x+.2,'joint':x+1.} if name=='fit100' else {'baseline':x+2.,'fixed':x+1.,'joint':x}
                return banks,dict(n=len(x))
            ctx.enter_context(patch.object(runner,'measured',side_effect=measure))
            runner.run('fit')
            self.assertTrue((root/'fit.json').is_file())
            self.assertFalse((root/'development160.json').exists())
            runner.run('run')
            self.assertEqual(runner.read(root/'completion.json')['selected'],'fixed')
            create.side_effect=AssertionError('CPU verification cannot start a GPU')
            runner.run('verify')
            report=runner.read(root/'development160.json')
            self.assertLess(report['scores']['joint']['fid'],report['scores']['fixed']['fid'])
            self.assertEqual(report['contrasts']['selected_minus_baseline']['candidate'],'fixed')


if __name__=='__main__':
    unittest.main()
