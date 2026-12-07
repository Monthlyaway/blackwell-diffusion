"""CPU-only checks for the static floor fit, source routing and independent 50-step confirmation."""
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import flux_dev_floor_fid as floor
from test_flux_dev_v_row_fid import Evaluator


class Physical(TestCase):
    def test_byte_changes_and_restoration_and_wrong_packed_source(self):
        a=torch.arange(8).bfloat16()
        left,right=a.clone(),a.clone()
        left[1],right[1]=12,34
        states={'unit':a.clone(),'p13':left,'p7':right}
        h={k:floor.tensor_digest(v) for k,v in states.items()}
        activation=floor.FloorStates(a,states,h)
        for k in ('p13','p7','unit','p7','p13','unit'):
            activation.activate(k)
            self.assertEqual(a.tolist(),states[k].tolist())
        a[2]=94
        with self.assertRaisesRegex(ValueError,'native active'):
            floor.FloorStates(a,states,h)

    def test_ties_strict_gate_and_stratified_equal_deletions(self):
        self.assertEqual(floor.choose({a:{'fid':1} for a in floor.ARMS}),'unit')
        self.assertEqual(floor.choose({a:{'fid':2 if a=='unit' else 1} for a in floor.ARMS}),'p13')
        a='p7'
        scores={'unit':{'fid':10},a:{'fid':9}}
        self.assertTrue(floor.advance(a,scores,{'unit':1.,a:1.05}))
        self.assertFalse(floor.advance(a,scores,{'unit':1.,a:1.051}))
        scores[a]['fid']=10
        self.assertFalse(floor.advance(a,scores,{'unit':1.,a:1.}))
        rows=[dict(id=str(i),category=str(i%10)) for i in range(256)]
        groups=floor.stratify(rows)
        self.assertEqual(set(Counter(groups).values()),{32})
        self.assertEqual(groups.tolist(),floor.stratify(rows).tolist())
        for c in set(r['category'] for r in rows):
            n=np.bincount(groups[[r['category']==c for r in rows]],minlength=8)
            self.assertLessEqual(n.max()-n.min(),1)


class Routing(TestCase):
    def test_sealed_historical_route_remains_when_v_fit_appears(self):
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            root=Path(tmp)
            dest=root/'floor'
            v=root/'v'
            stack.enter_context(patch.object(floor,'OUT',dest))
            stack.enter_context(patch.object(floor,'VROOT',v))
            original=dict(source='historical',fid=1.,feature_sha256='historic')
            stack.enter_context(patch.object(floor,'historical',return_value=(None,None,original)))
            floor.inherited([],{},False)
            floor.common.save(v/'selection.json',{})
            with patch.object(floor.common,'phase',side_effect=AssertionError('rewrote sealed route')):
                self.assertEqual(floor.inherited([],{},True)[2],original)

    def test_prefers_verified_v_unit_and_rejects_changed_feature(self):
        with TemporaryDirectory() as tmp,ExitStack() as stack:
            root=Path(tmp)
            v=root/'v'
            out=root/'floor'
            rows=[dict(id=str(i)) for i in range(128)]
            mat=np.zeros((len(rows),2048),dtype=np.float32)
            candidate=mat.copy()
            candidate[:,0]=1
            common=floor.common
            spec={k:None for k in ('checkpoint_sha256','scorer','steps','resolution','guidance','cohorts','generation_tf32')}
            spec['scorer']={}
            for obj,key,value in ((floor,'OUT',out),(floor,'VROOT',v),(floor,'historical',lambda *args:(mat,mat,dict(source='historical',fid=0.,feature_sha256='old'))),
                    (common,'register',lambda **kwargs:(spec,dict(search=rows))),(common,'bind',lambda *args,**kwargs:({},dict(unit='native')))):
                stack.enter_context(patch.object(obj,key,value))
            folder=v/'fit128'
            common.save(v/'implementation.json',{})
            common.save(folder/'execution.json',{})
            run=floor.digest(folder/'execution.json')
            features=folder/'features'
            features.mkdir()
            hashes={}
            for a,arr in [('unit',candidate),('reference',mat)]:
                path=features/(a+'.npz')
                np.savez(path,features=arr,ids=[r['id'] for r in rows],provenance=json.dumps(dict(arm=a,run=run,ordered_image_receipts_sha256='commits')))
                hashes[a]=floor.digest(path)
            report=dict(run=run,n=128,physical={'unit':'native'},scores={'unit':{'fid':1.}},implementation_sha256='impl',
                        ordered_receipts_sha256='commits',feature_sha256=hashes)
            common.save(v/'selection.json',report)
            stack.enter_context(patch.object(common,'phase',return_value=report))
            bank,_,source=floor.inherited(rows,spec,False)
            self.assertEqual(source['source'],'v_row_fit')
            np.testing.assert_array_equal(bank,candidate)
            (features/'unit.npz').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'checksum'):
                floor.inherited(rows,spec,True)


class Ordinary(TestCase):
    def setUp(self):
        self.stack=ExitStack()
        self.addCleanup(self.stack.close)
        root=Path(self.stack.enter_context(TemporaryDirectory()))
        self.out=root/'output'
        self.calls=Counter()
        self.last=None
        self.failure=None
        self.evaluator=Evaluator()
        self.offset=dict(unit=3,p13=1,p7=0)
        self.cohorts={}
        self.fixed='9'*64
        self.archive={}
        for split,n in [('search',16),('confirm',24)]:
            rows=[]
            for i in range(n):
                name=f'{split}{i}'
                p=root/(name+'.png')
                Image.new('RGB',(8,8),(i+50,0,0)).save(p)
                rows.append(dict(id=name,filename=name,reference_image=str(p),seed=i,prompt=name,category=str(i%3)))
            self.cohorts[split]=rows
            self.archive[split]=self.evaluator.fid_features([Path(r['reference_image']) for r in rows])
        self.spec=dict(model='dev',source_design_sha256='src',active_packed_sha256={a:floor.objhash(a) for a in floor.ARMS},
            checkpoint_sha256='official',generation_tf32={},uncertainty=dict(indices=floor.stratify(self.cohorts['confirm']).tolist()),
            cohorts={s:{'n':len(r)} for s,r in self.cohorts.items()},scorer={'blas_thread_environment':{}})
        for name in ('protocol.json','implementation.json'):
            floor.common.save(self.out/name,{})
        for obj,k,v in [(floor,'OUT',self.out),(floor,'VROOT',root/'unavailable'),(floor,'register',lambda *args:(self.spec,self.cohorts)),
            (floor,'bind',lambda *args:{}),(floor,'Deployment',lambda *args:self),(floor.common,'exclusive',lambda:None),
            (floor,'historical',self.historical),(torch.cuda,'synchronize',lambda:None),(torch.cuda,'get_device_name',lambda:'fixture RTX 5090')]:
            self.stack.enter_context(patch.object(obj,k,v))

    def historical(self,split,rows,spec):
        true=self.archive[split]
        old=true.copy()
        old[:,0]+=self.offset['unit']
        if split=='confirm':
            old[:,0]+=1
        return old,true,dict(source='historical',feature_sha256='old-'+split,fid=floor.fid_terms(old,true)['fid'])

    def restore_and_check(self):
        self.last='unit'

    def activate(self,a):
        self.last=a

    def image(self,a,r):
        if self.failure==(a,r['id']):
            raise RuntimeError('interrupted')
        self.assertEqual(self.last,a)
        self.calls[a,r['id']]+=1
        return Image.new('RGB',(1024,1024),(50+r['seed']+self.offset[a],0,0))

    def test_resume_both_new_candidates_replay_confirm_unit_against_gold(self):
        self.failure=('p13',self.cohorts['search'][5]['id'])
        with self.assertRaisesRegex(RuntimeError,'interrupted'):
            floor.execute('fit')
        self.failure=None
        selection=floor.execute('fit')
        self.assertEqual(selection['winner'],'p7')
        self.assertEqual(selection['cost']['committed_quality_images'],32)
        self.assertEqual(len(selection['cost']['unresolved_attempts']),1)
        self.assertNotIn(('unit',self.cohorts['search'][0]['id']),self.calls)
        done=floor.execute('confirm')
        self.assertEqual(done['status'],'measured')
        self.assertEqual(done['new_quality_images'],48)
        self.assertEqual(done['new_timing_calls'],26)
        self.assertEqual(sum(self.calls.values()),32+48+26)
        cf=floor.read(self.out/'confirmation.json')
        self.assertAlmostEqual(cf['repeat_fresh_minus_historical']['full']['difference'],-7,places=7)
        self.assertAlmostEqual(cf['selected_minus_unit']['full']['difference'],-9,places=7)
        self.assertEqual(self.last,'unit')
        self.assertEqual(done,floor.execute('verify'))
        self.assertEqual(sum(self.calls.values()),32+48+26)
        (self.out/'confirm256/images/unit/confirm0.png').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'image'):
            floor.execute('verify')

    def test_unit_fit_closes_without_donor_or_timing_dependency(self):
        self.offset={'unit':0,'p13':1,'p7':2}
        end=floor.execute('fit')
        self.assertEqual((end['status'],end['advance'],end['n'],end['new_quality_images'],end['new_timing_calls']),('closed_unit',False,0,0,0))
        self.assertFalse((self.out/'confirm256').exists())
        self.assertEqual(floor.execute('verify'),end)


if __name__=='__main__':
    main()
