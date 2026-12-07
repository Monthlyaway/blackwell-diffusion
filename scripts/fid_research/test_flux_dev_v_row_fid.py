"""CPU fixtures for signed physical dev V states, empirical FID selection and ordinary confirmation."""
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
from PIL import Image
from safetensors.torch import save_file
import torch

import flux_dev_v_row_fid as study
import flux_dev_v_row_calibration as calib


class Physical(TestCase):
    def test_install_only_v_rows_and_restore_unit_exactly(self):
        with TemporaryDirectory() as temp:
            directory=Path(temp)
            keys=['a.attn.to_qkv.proj_up','b.attn.add_qkv_proj.proj_up']
            gen=torch.Generator().manual_seed(78)
            logical={k:torch.randn(384,32,generator=gen).bfloat16() for k in keys}
            direction=torch.linspace(-1/32,1/32,128,dtype=torch.float64)
            targets={k:calib.packed_state(v,direction,0) for k,v in logical.items()}
            raw={k:study.raw_hash(v) for k,v in targets.items()}
            receipt=dict(unit_tensor_sha256=raw,states={})
            for a,alpha in [('plus',1),('minus',-1)]:
                bank={k:calib.packed_state(v,direction,alpha) for k,v in logical.items()}
                path=directory/(a+'.safetensors')
                save_file(bank,str(path))
                receipt['states'][a]=dict(file=path.name,sha256=study.digest(path),tensor_sha256={k:study.raw_hash(v) for k,v in bank.items()})
            state=study.PackedStates(targets,receipt,directory)
            for arm in ('plus','minus','unit'):
                state.activate(arm)
                for k,v in targets.items():
                    data=calib.PACK.unpack_lowrank_weight(v,down=False)
                    self.assertTrue(torch.equal(data[:256],logical[k][:256]))
                    self.assertTrue(torch.equal(data[256:],calib.scaled_rows(logical[k][256:],direction,study.ALPHA[arm])))
            self.assertEqual({k:study.raw_hash(v) for k,v in targets.items()},raw)
            with self.assertRaisesRegex(ValueError,'map'):
                study.PackedStates(dict(targets,unexpected=targets[keys[0]]),receipt,directory)
            (directory/receipt['states']['plus']['file']).write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError,'signature'):
                study.PackedStates(targets,receipt,directory)

    def test_empirical_ties_and_latency_threshold(self):
        def result(**fids):
            return {k:{'fid':v} for k,v in fids.items()}
        self.assertEqual(study.choose(result(unit=2.,plus=2.,minus=2.)),'unit')
        self.assertEqual(study.choose(result(unit=3.,plus=2.,minus=2.)),'plus')
        self.assertEqual(study.choose(result(unit=3.,plus=2.,minus=1.)),'minus')
        fid=result(unit=5.,minus=4.)
        self.assertTrue(study.advances('minus',fid,dict(unit=1.,minus=1.05)))
        self.assertFalse(study.advances('minus',fid,dict(unit=1.,minus=1.051)))
        self.assertFalse(study.advances('minus',result(unit=5.,minus=5.),dict(unit=1.,minus=1.)))
        with self.assertRaises(ValueError):
            study.choose(result(unit=3.,plus=np.nan,minus=1.))
        self.assertEqual(len(study.v_targets()),76)


class Evaluator:
    def fid_features(self,paths):
        values=[]
        for p in paths:
            with Image.open(p) as im:
                values.append(im.getpixel((0,0))[0])
        x=np.zeros((len(paths),2048),dtype=np.float32)
        x[:,0]=np.asarray(values,dtype=np.float32)
        return x


class DevImages(TestCase):
    def setUp(self):
        self.stack=ExitStack()
        self.addCleanup(self.stack.close)
        self.root=Path(self.stack.enter_context(TemporaryDirectory()))
        self.out=self.root/'v_row_gain_fid_v1'
        self.stack.enter_context(patch.object(study,'OUT',self.out))
        self.stack.enter_context(patch.object(study,'exclusive'))
        self.stack.enter_context(patch.object(torch.cuda,'synchronize'))
        self.stack.enter_context(patch.object(torch.cuda,'get_device_name',return_value='fixture RTX 5090'))
        self.calls=Counter()
        self.interrupt=None
        self.offsets={'unit':3,'plus':6,'minus':0}
        self.last=None
        self.evaluator=Evaluator()
        self.cohorts={}
        for name,n in [('search',16),('confirm',24)]:
            rows=[]
            for i in range(n):
                fname=f'{name}-{i}'
                ref=self.root/(fname+'.png')
                Image.new('RGB',(8,8),(30+i,0,0)).save(ref)
                rows.append(dict(id=fname,filename=fname,category='all',seed=i,prompt=fname,reference_image=str(ref)))
            self.cohorts[name]=rows
        self.spec=dict(checkpoint_sha256='official',generation_tf32=dict(cudnn=True,matmul=False),
                       historical_unit=dict(fid=170.1502),cohorts={k:{'n':len(v)} for k,v in self.cohorts.items()},
                       scorer=dict(mode='clean',tf32=False))
        self.physical={a:study.objhash(a) for a in study.ROLES}
        study.save(self.out/'protocol.json',self.spec)
        study.save(self.out/'implementation.json',{'test':'implementation'})
        self.stack.enter_context(patch.object(study,'register',return_value=(self.spec,self.cohorts)))
        self.stack.enter_context(patch.object(study,'bind',return_value=({},self.physical)))
        self.construct=self.stack.enter_context(patch.object(study,'Deployment',return_value=self))

    def activate(self,arm):
        self.last=arm

    def image(self,arm,row):
        self.assertEqual(arm,self.last)
        key=(row['id'],arm)
        if self.interrupt==key:
            self.interrupt=None
            raise RuntimeError('fixture interrupted')
        self.calls[key]+=1
        return Image.new('RGB',(1024,1024),(30+row['seed']+self.offsets[arm],0,0))

    def test_resume_partial_row_selects_by_fid_and_replays_pairs_and_cost(self):
        row=self.cohorts['search'][0]
        schedule=study.orders(self.cohorts['search'],list(study.ROLES),'flux-dev-v-row/fit128')
        order=schedule[row['id']]
        self.interrupt=(row['id'],order[1])
        with self.assertRaisesRegex(RuntimeError,'fixture interrupted'):
            study.execute('fit')
        self.assertEqual(self.calls[(row['id'],order[0])],1)
        first=self.out/'fit128/images'/order[0]/(row['filename']+'.png')
        first_time=first.stat().st_mtime_ns
        done=study.execute('run')
        self.assertEqual(self.construct.call_count,2)
        self.assertEqual(first.stat().st_mtime_ns,first_time)
        self.assertEqual((done['status'],done['selected'],done['n'],done['new_quality_images']),('measured','minus',24,48))
        fit=study.read(self.out/'selection.json')
        self.assertEqual(fit['local_weight_error_choice'],'plus')
        self.assertEqual(fit['cost']['committed_quality_images'],48)
        self.assertEqual(len(fit['cost']['unresolved_attempts']),1)
        saved=self.calls.copy()
        self.assertEqual(study.execute('verify'),done)
        self.assertEqual(saved,self.calls)
        confirm=study.read(self.out/'confirmation.json')
        self.assertEqual(confirm['cost']['completed_operations'],dict(quality=48,score=3,warmup=6,timed=20))
        contrast=confirm['selected_minus_unit']
        self.assertEqual((contrast['groups'],contrast['group_size']),(8,3))
        self.assertEqual(sorted(sum(contrast['omitted_indices'],[])),list(range(24)))
        self.assertAlmostEqual(contrast['full']['difference'],-9.,places=8)
        self.assertEqual({k:len(v) for k,v in study.read(self.out/'confirm256/latency.json')['samples'].items()},{'unit':10,'minus':10})
        self.assertEqual(study.read(self.out/'fit128/attempts/quality'/order[0]/row['filename']/'0.json')['order'],order)
        first.write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError,'image'):
            study.execute('verify')

    def test_unit_winner_closes_without_validation_or_clock(self):
        self.offsets=dict(unit=0,plus=4,minus=8)
        done=study.execute('run')
        self.assertEqual((done['selected'],done['status'],done['n'],done['new_timing_calls']),('unit','closed_unit',0,0))
        self.assertFalse((self.out/'confirm256').exists())
        self.assertEqual(study.execute('verify'),done)

    def test_interrupted_clock_uses_one_new_complete_session(self):
        root=self.out/'confirm256'
        timed=self.cohorts['search'][:13]
        arms=['unit','minus']
        self.interrupt=(timed[4]['id'],'minus')
        with self.assertRaisesRegex(RuntimeError,'fixture interrupted'):
            study.clock_session(root,timed,arms,'run',self)
        self.assertFalse((root/'latency.json').exists())
        clock=study.clock_session(root,timed,arms,'run',self)
        self.assertEqual(clock['session'],1)
        self.assertEqual({k:len(v) for k,v in clock['samples'].items()},{a:10 for a in arms})
        saved=self.calls.copy()
        self.assertEqual(study.clock_session(root,timed,arms,'run',None),clock)
        self.assertEqual(saved,self.calls)
        clock['samples']['unit'][0]['seed']+=1
        study.save(root/'latency.json',clock)
        with self.assertRaisesRegex(ValueError,'timing'):
            study.clock_session(root,timed,arms,'run',None)


if __name__=='__main__':
    main()
