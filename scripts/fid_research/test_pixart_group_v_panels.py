"""CPU-only branch and provenance checks for the registered V group deployment panels."""
from collections import Counter
from contextlib import ExitStack, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import pixart_group_v_panels as panel


class GroupPanels(unittest.TestCase):
    def setUp(self):
        self.context=ExitStack()
        self.addCleanup(self.context.close)
        self.temp=Path(self.context.enter_context(TemporaryDirectory(dir=panel.parent.ROOT/'artifacts')))
        self.out=self.temp/'study'
        self.context.enter_context(patch.object(panel.fit,'OUT',self.out))
        self.mock(panel,'register',return_value='registered-panel-fixture')
        self.mock(panel.line,'embedding_receipt',return_value='embedding-fixture')
        self.hashes={r:'signature-'+r for r in panel.fit.ARMS}
        self.mock(panel.fit,'weights',side_effect=lambda:({r:{} for r in self.hashes},self.hashes,{}))
        self.runtime=self.mock(panel.parent,'runtime')
        self.fixed=self.mock(panel.parent,'FixedPixArtDown',return_value=SimpleNamespace(enabled=nullcontext))
        self.mock(panel.grid,'score_precision',nullcontext)
        self.mock(panel.grid,'exclusive',return_value=None)
        self.mock(panel.grid.torch.cuda,'synchronize',return_value=None)
        self.calls=Counter()
        self.offsets={panel.fit.DOWN:1,panel.fit.UP:5,panel.fit.ANCHOR:2,panel.fit.CENTER:3,panel.fit.BASE:4}
        self.inject_bad_reference=False
        self.omit_anchor=True
        self.omit_center=False
        self.wrong_search_anchor=False

        class Deployment:
            def __init__(inner,weights,mixed):
                inner.native=SimpleNamespace(transformer=object())
                inner.arms=set(weights)
            def activate(inner,arm):
                assert arm in inner.arms
            def image(inner,arm,row):
                self.calls[row['split'],arm]+=1
                return Image.new('RGB',(1024,1024),(row['index']+self.offsets[arm],0,0))
        self.mock(panel.grid,'Deployment',Deployment)

        class Inception:
            def __init__(inner,device,batch_size):
                pass
            def fid_features(inner,paths):
                y=np.zeros((len(paths),2048),np.float32)
                for i,p in enumerate(paths):
                    with Image.open(p) as image:
                        y[i,0]=image.getpixel((0,0))[0]
                return y
        self.mock(panel.grid,'ImageEvaluator',Inception)
        self.spec={'panels':{k:{'manifest':k+'-manifest'} for k in ['fit','search','confirm']},'scorer':{'mode':'fixture'}}
        self.panels={}
        for stage in ['search','confirm']:
            rows=[]
            for i in range(20):
                p=self.temp/(stage+str(i)+'.png')
                Image.new('RGB',(2,2),(i,0,0)).save(p)
                rows.append(dict(index=i,id=stage+str(i),filename=p.stem,reference_image=str(p),seed=i,category='a',split=stage))
            self.panels[stage]=rows
        self.mock(panel,'load',return_value=(self.spec,self.panels))
        self.mock(panel.line,'add_prior_banks',side_effect=self.peers)
        panel.record(self.out/'implementation.json',{'fixture':'fit implementation'})
        panel.record(self.out/'fit/execution.json',{'fixture':'fit run'})
        self.stage_winner(panel.fit.DOWN)

    def mock(self,module,attr,*args,**kwargs):
        return self.context.enter_context(patch.object(module,attr,*args,**kwargs))

    def stage_winner(self,role):
        order=[panel.fit.ANCHOR,panel.fit.DOWN,panel.fit.UP]
        scores={arm:float(1 if arm==role else 5) for arm in order}
        info=dict(scores=scores,winner=role,advance=role!=panel.fit.ANCHOR,manifest='fit-manifest',fit_n=40,
                  real_n=2500,new_images=80,impl=panel.digest(self.out/'implementation.json'),
                  run=panel.digest(self.out/'fit/execution.json'),physical=self.hashes.copy())
        panel.record(self.out/'fit.json',info)

    def peers(self,stage,spec,rows,embeddings):
        self.assertIs(spec,self.spec)
        real=np.zeros((len(rows),2048),np.float32)
        real[:,0]=[r['index'] for r in rows]
        arms=[panel.fit.ANCHOR] if stage=='search' else [panel.fit.BASE]
        if stage=='confirm' and not self.omit_center:
            arms.append(panel.fit.CENTER)
        if stage=='confirm' and not self.omit_anchor:
            arms.append(panel.fit.ANCHOR)
        bank={}
        for arm in arms:
            arr=real.copy()
            arr[:,0]+=self.offsets[arm]
            bank[self.hashes[arm]]=(arr,self.temp,arm,'borrowed-fixture-'+arm)
        if self.inject_bad_reference:
            real[0,0]=1
        poll_hash=self.hashes[panel.fit.CENTER if self.wrong_search_anchor else panel.fit.ANCHOR]
        return bank,real,'ref-'+stage,{}, {'fixture':True}, {'physical':{panel.poll.POLL:poll_hash}}

    def run_stage(self,stage):
        with patch('sys.argv',['pixart_group_v_panels.py',stage]):
            panel.main()
        return panel.read(self.out/stage/('selection.json' if stage=='search' else 'completion.json'))

    def test_fit_rejection_both_zero(self):
        self.stage_winner(panel.fit.ANCHOR)
        one=self.run_stage('search')
        two=self.run_stage('confirm')
        self.assertEqual([v['status'] for v in (one,two)],['not_advanced']*2)
        self.assertEqual([v['new_images'] for v in (one,two)],[0,0])
        self.runtime.assert_not_called()

    def test_fid100_tie_retains_anchor_and_bad_search_reference_rejected(self):
        self.offsets[panel.fit.DOWN]=self.offsets[panel.fit.ANCHOR]
        self.inject_bad_reference=True
        with self.assertRaisesRegex(ValueError,'different matched reference'):
            self.run_stage('search')
        self.inject_bad_reference=False
        out=self.run_stage('search')
        self.assertEqual((out['winner'],out['advance'],out['delta_to_anchor']),(panel.fit.ANCHOR,False,0.0))
        self.assertEqual(out['new_images'],20)
        self.assertEqual(self.calls['search',panel.fit.DOWN],20)
        self.assertEqual(self.run_stage('confirm')['reason'],'no strict improvement at FID100')
        self.assertEqual(sum(n for (s,_),n in self.calls.items() if s=='confirm'),0)

    def test_confirm_missing_anchor_and_replay(self):
        self.assertTrue(self.run_stage('search')['advance'])
        result=self.run_stage('confirm')
        self.assertEqual(result['generated_labels'],[panel.fit.DOWN,panel.fit.ANCHOR])
        self.assertEqual(result['new_images'],40)
        self.assertEqual(len(result['contrasts']),3)
        self.assertEqual(set(result['timing']['seconds']),{panel.fit.DOWN,panel.fit.ANCHOR,panel.fit.CENTER,panel.fit.BASE})
        self.assertEqual(result['timing']['new_timed_calls'],40)
        self.assertEqual(result['timing']['new_warmup_calls'],12)
        for arm in (panel.fit.DOWN,panel.fit.ANCHOR):
            self.assertEqual(self.calls['confirm',arm],20+13)
        self.assertEqual(self.calls['confirm',panel.fit.BASE],13)
        self.assertEqual(self.calls['confirm',panel.fit.CENTER],13)
        self.assertEqual(self.fixed.call_count,1)
        calls=self.calls.copy()
        self.assertEqual(self.run_stage('confirm'),result)
        self.assertEqual(self.calls,calls)
        (self.out/'confirm/images'/panel.fit.ANCHOR/'confirm2.png').write_bytes(b'broken')
        with self.assertRaisesRegex(ValueError,'receipt changed'):
            self.run_stage('confirm')
        self.assertEqual(self.calls,calls)

    def test_physical_and_shared_control_guards(self):
        saved=panel.read(self.out/'fit.json')
        saved['physical'][panel.fit.DOWN]='other-weights'
        panel.record(self.out/'fit.json',saved)
        with self.assertRaisesRegex(ValueError,'different packed'):
            self.run_stage('search')
        self.stage_winner(panel.fit.DOWN)
        self.wrong_search_anchor=True
        with self.assertRaisesRegex(ValueError,'actual V='):
            self.run_stage('search')
        self.wrong_search_anchor=False
        self.run_stage('search')
        self.omit_center=True
        with self.assertRaisesRegex(ValueError,'control bank is missing'):
            self.run_stage('confirm')
        self.assertFalse((self.out/'confirm/completion.json').exists())

    def test_measured_anchor_borrowed_at_confirmation(self):
        self.omit_anchor=False
        self.run_stage('search')
        result=self.run_stage('confirm')
        self.assertEqual(result['generated_labels'],[panel.fit.DOWN])
        self.assertEqual(result['new_images'],20)
        self.assertEqual(self.calls['confirm',panel.fit.ANCHOR],13)

    def test_interrupted_search_keeps_verified_rows(self):
        original = panel.grid.Deployment.image

        def interrupt(deployment, arm, row):
            if row['index'] == 7:
                raise InterruptedError('interrupted at row seven')
            return original(deployment, arm, row)

        with patch.object(panel.grid.Deployment, 'image', interrupt):
            with self.assertRaisesRegex(InterruptedError, 'row seven'):
                self.run_stage('search')
        receipts = self.out/'search/rows'
        verified = {p: p.read_bytes() for p in receipts.glob('*.json')}
        self.assertEqual(len(verified), 7)
        self.assertFalse((self.out/'search/selection.json').exists())
        self.assertTrue(self.run_stage('search')['advance'])
        self.assertEqual(self.calls['search',panel.fit.DOWN], 20)
        self.assertEqual({p: p.read_bytes() for p in verified}, verified)


if __name__=='__main__':
    unittest.main()
