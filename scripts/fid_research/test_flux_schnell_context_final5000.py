import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import flux_schnell_context_final5000 as final
from verify_deployment_table import gaussian_fid


class FinalGate(unittest.TestCase):
    def test_strict_gate_recomputed_despite_better_offline_head(self):
        scores=dict(unit=12.,challenger=10.,official=11.,adaptive=10.)
        times=dict(unit=1.,challenger=.8,official=.7,adaptive=1.05)
        receipt=dict(n=2000,new_native_images=2000,gates=dict(quality=False,speed=True),advance_final5000=False)
        self.assertFalse(final.qualified(receipt,scores,times)['quality'])
        with self.assertRaises(ValueError):
            final.qualified({**receipt,'advance_final5000':True},scores,times)
        scores['adaptive']=9.99
        self.assertTrue(all(final.qualified({**receipt,'gates':{'quality':True,'speed':True},'advance_final5000':True},
                                            scores,times).values()))
        with self.assertRaises(ValueError):
            final.qualified(receipt,scores,{**times,'adaptive':1.05001})

    def test_zero_image_close_validates_without_final_controls(self):
        with tempfile.TemporaryDirectory() as d,patch.object(final,'OUT',Path(d)):
            result=dict(advance_final5000=False,fid2000={a:18. for a in final.ARMS},
                        median_seconds={a:1. for a in final.ARMS})
            for filename in ('protocol.json','implementation.json','decision.json'):
                final.fit.save(Path(d)/filename,result)
            final.close_gate(result)
            self.assertEqual(final.read(Path(d)/'completion.json')['new_quality_images'],0)
            self.assertEqual(final.read(Path(d)/'completion.json')['new_timing_calls'],0)
            self.assertTrue((Path(d)/'verified.sha256').is_file())
            (Path(d)/'ordinary').mkdir()
            with self.assertRaises(ValueError):
                final.close_gate(result)

    def test_full_and_stratified_paired_recomputation(self):
        reference,*f = np.random.default_rng(934).normal(size=(5,100,5))
        banks = dict(zip(final.ARMS,f,strict=True))
        labels = np.arange(len(reference))%10
        result = final.estimates(banks,reference,labels)
        for a in final.ARMS:
            self.assertAlmostEqual(gaussian_fid(banks[a],reference),result['scores'][a]['fid'])
        for c in final.prior.STATIC:
            paired = result['paired']['adaptive_minus_'+c]
            drop = []
            for g in range(10):
                ix = labels!=g
                drop.append(gaussian_fid(banks['adaptive'][ix],reference[ix])-gaussian_fid(banks[c][ix],reference[ix]))
            np.testing.assert_allclose(paired['delete_group_deltas'],drop,atol=1e-9)
            self.assertAlmostEqual(paired['se'],float(3*np.std(drop)))

    def test_dynamic_and_fixed_native_receipts_resume_and_reject_wrong_prompt(self):
        from PIL import Image
        import flux_schnell_context_final_native as stage
        rows = [dict(id=str(i),filename=str(i),seed=i,category='q') for i in range(15)]
        fresh,timed = rows[:2],rows[2:]
        image = Image.new('RGB',(1024,1024))
        def route(r):
            hi = r['seed']%2 == 0
            return dict(id=r['id'],cost=-1. if hi else 1.,challenger=hi,t5_bf16_sha256=r['id'])
        class FakeDeployment:
            def __init__(self,*args):
                self.trace=None
            def activate(self,arm):
                self.arm=arm
            def runtime(self):
                return dict(capture='cpu-fixture')
            def image(self,a,r):
                if a=='adaptive':
                    self.last_route=route(r)
                    if self.trace is not None:
                        self.trace.append(self.last_route)
                return image
        def bench(trial,live,clock_rows,arms,run):
            for r in clock_rows:
                live.image('adaptive',r)
            record = dict(run=run,warmup=3,timed=10,order=stage.timing_order(clock_rows,arms),
                          samples={a:[dict(id=r['id'],seed=r['seed'],seconds=.5) for r in clock_rows[3:]] for a in arms},
                          median_seconds={a:.5 for a in arms})
            stage.native.sealed(trial/'latency.json',record)
        with tempfile.TemporaryDirectory() as folder,patch.object(stage,'OUT',Path(folder)),patch.object(
                stage.native,'Deployment',FakeDeployment),patch.object(stage,'benchmark',bench):
            d = Path(folder)
            route_path = d/'routes.json'
            raw = [route(r) for r in rows]
            selection=final.digest(final.fit.OUT/'selection.json')
            stage.native.sealed(route_path,dict(selection=selection,ids=[r['id'] for r in rows],conditions=raw,
                 predicted_cost=[x['cost'] for x in raw],adaptive=[x['challenger'] for x in raw]))
            stage.native.sealed(d/'execution.json',dict(routes=final.digest(route_path)))
            stage.native.sealed(d/'decision.json',dict(advance_final5000=True))
            run = final.digest(d/'execution.json')
            inputs = (fresh,timed,{},['adaptive','challenger'],run)
            paths,report=stage.generate(*inputs,verify=False)
            self.assertEqual(report['new_images'],{'adaptive':2,'challenger':2})
            self.assertEqual(report['high_gain_count'],1)
            self.assertEqual(stage.generate(*inputs,verify=True),(paths,report))
            old=final.read(d/'ordinary/rows/0.json')
            stage.native.save(d/'ordinary/rows/0.json',{**old,'t5_bf16_sha256':'foreign'})
            with self.assertRaises(ValueError):
                stage.generate(*inputs,verify=True)
