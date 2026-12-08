from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import flux_error_grid_render as render
import flux_error_grid_score as score


STOCK=[1.,.75,.5,.25,0.]
FULL=[1.,.8125,.5625,.25,0.]
HALF=[1.,.78125,.53125,.25,0.]
GRIDS=dict(stock=STOCK,half=HALF,full=FULL)


class GridImageScoring(unittest.TestCase):
    def test_exact_all_image_fid_and_physical_float32_ties(self):
        aliased=dict(stock=STOCK,half=HALF,full=[*HALF[:1],HALF[1]+1e-10,*HALF[2:]])
        roles=score.aliases(aliased)
        self.assertEqual(roles,dict(stock='stock',half='half',full='half'))
        with self.assertRaisesRegex(ValueError,'width bounds'):
            score.aliases({**GRIDS,'full':[1,1,.5,0,0]})
        rng=np.random.default_rng(59)
        x=rng.normal(size=(16,5))
        bank=dict(real=x+3,stock=x+2,half=x.copy())
        winner,primary,matched=score.fit_scores(bank,x,roles)
        self.assertEqual(winner,'half')
        self.assertEqual(primary['half'],primary['full'])
        self.assertLess(matched['stock'],matched['half'])
        self.assertAlmostEqual(primary['stock'],20.,places=9)
        ties=score.fit_scores({**bank,'stock':bank['half']},x,roles)
        self.assertEqual(ties[0],'stock')

    def setUp(self):
        self.stack=ExitStack()
        self.addCleanup(self.stack.close)
        tmp=Path(self.stack.enter_context(TemporaryDirectory(dir=score.ROOT)))
        self.tmp=tmp
        self.out=tmp/'study'
        self.local=tmp/'images'
        self.stack.enter_context(patch.object(score,'OUT',self.out))
        self.stack.enter_context(patch.object(score.design,'LOCAL',self.local))
        self.stack.enter_context(patch.object(score,'MATCHED_PROTOCOL',tmp/'base.json'))
        self.stack.enter_context(patch.object(score.design,'TRAIN',tmp/'train.json'))
        self.stack.enter_context(patch.object(score.design,'HOLD',tmp/'hold.json'))
        self.roots=dict(protocol='protocol',geometry='measured geometry')
        self.choice=dict(**self.roots,winner='half',grid=HALF)
        self.put(self.out/'selection.json',self.choice)

    def put(self,path,record):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(record))
        return score.digest(path)

    def source_fixture(self):
        stage='fit'
        folder=self.out/stage/'native'
        rows=[]
        refs=[]
        for i in range(4):
            p=self.tmp/f'{i}.jpg'
            Image.new('RGB',(4,4),color=(i,0,0)).save(p)
            refs.append(score.digest(p))
            rows.append(dict(id=f'id{i}',filename=f'row{i}',seed=100+i,reference_image=str(p)))
        self.put(score.design.TRAIN,rows)
        self.put(score.MATCHED_PROTOCOL,dict(real_train_sha256=refs))
        self.stack.enter_context(patch.object(score.design,'quality_rows',return_value=rows))
        roots=self.roots
        grids=dict(stock=STOCK,half=HALF,full=HALF)
        roles=score.aliases(grids)
        run=self.put(folder/'execution.json',dict(grids={k:grids[k] for k in ('stock','half')}))
        hashes=[]
        for i,r in enumerate(rows):
            images={}
            for j,k in enumerate(('stock','half')):
                p=self.local/k/(r['filename']+'.png')
                p.parent.mkdir(parents=True,exist_ok=True)
                Image.new('RGB',(4,4),color=(i,j+10,0)).save(p)
                images[k]=dict(path=score.rel(p),sha256=score.digest(p))
            hashes.append(self.put(folder/'rows'/(r['filename']+'.json'),dict(id=r['id'],seed=r['seed'],images=images)))
        gen=dict(**roots,run=run,selection=None,arms=['stock','half'],aliases=roles,row_sha256=hashes)
        self.put(folder/'generated.json',gen)
        self.stack.enter_context(patch.object(render,'verify_generated',return_value=gen))
        self.stack.enter_context(patch.object(score,'scoring_policy',return_value={'device':'cpu','threads':3,'batch_size':8}))
        class Toy:
            def fid_features(self,images):
                return np.broadcast_to(np.arange(len(images),dtype=np.float32)[:,None],(len(images),2048)).copy()
        self.stack.enter_context(patch.object(score,'ImageEvaluator',return_value=Toy()))
        return grids,roles

    def test_feature_receipt_binds_images_and_detects_damaged_bank_and_row(self):
        grids,roles=self.source_fixture()
        def cache(write):
            return score.archive('fit',self.roots,grids,roles,None,extract=write)
        rows,bank,refs,binding=cache(True)
        self.assertEqual(set(bank),{'stock','half','real'})
        self.assertEqual(len(refs),len(rows))
        self.assertEqual(cache(False)[3],binding)
        bankfile=self.out/'fit/features/stock.npz'
        original=bankfile.read_bytes()
        bankfile.write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError,'sealed grid Inception bank'):
            cache(True)
        bankfile.write_bytes(original)
        (self.local/'half/row1.png').write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError,'ordinary PNG'):
            cache(False)
        self.put(self.out/'fit/native/rows/row0.json',{'id':'foreign'})
        with self.assertRaisesRegex(ValueError,'Foreign prompt'):
            cache(False)

    def test_zero_call_stock_only_closure(self):
        selected=dict(**self.roots,winner='stock',grid=STOCK)
        self.put(self.out/'selection.json',selected)
        score.close(self.roots,selected)
        end=score.read(self.out/'completion.json')
        self.assertEqual((end['new_holdout_images'],end['new_warmup_calls'],end['new_timed_calls'],end['latency']),(0,0,0,None))
        (self.local/'holdout').mkdir(parents=True)
        with self.assertRaisesRegex(ValueError,'after stock closure'):
            score.close(self.roots,selected)

    def test_matched_clock_validation_and_actual_medians(self):
        expected=score.digest(self.out/'selection.json')
        files={}
        for i,p in enumerate(score.PRECISIONS):
            arms={'stock':1.+i,'half':2.+i}
            files[p]=dict(**self.roots,selection=expected,grids={a:GRIDS[a] for a in arms},orders=list(range(13)),
                          seconds={a:[v]*10 for a,v in arms.items()},warmup_seconds={a:[v]*3 for a,v in arms.items()})
            self.put(self.out/'clock'/p/'timing.json',files[p])
        with patch.object(render,'verify_clock',side_effect=lambda p:files[p]) as check:
            got=score.clocks(self.roots,GRIDS,self.choice)
            self.assertEqual(check.call_count,2)
            self.assertEqual(got['bf16']['median_seconds'],dict(stock=2.,half=3.))
            files['bf16']['selection']='foreign'
            self.put(self.out/'clock/bf16/timing.json',files['bf16'])
            with self.assertRaisesRegex(ValueError,'selected grid'):
                score.clocks(self.roots,GRIDS,self.choice)

    def test_four_arm_factorial_deletes_the_same_real_and_generated_prompts(self):
        rng=np.random.default_rng(451)
        x=rng.normal(size=(32,5))
        train=[dict(id='f',filename='fit',prompt='fit prompt')]
        held=[dict(id=f'h{i}',filename=f'held{i}',prompt=f'held prompt {i}') for i in range(32)]
        data={key:x+d*rng.normal(size=x.shape) for key,d in
              [('native_stock',1.4),('native_selected',.4),('bf16_stock',.9),('bf16_selected',.75)]}
        def fake(*args):
            return held,{**data,'real':x},['held SHA'],{}
        with patch.object(score,'archive',side_effect=fake):
            s=score.holdout(self.roots,GRIDS,score.aliases(GRIDS),self.choice,train,['fit SHA'])['statistics']
            idxs=[np.arange(32), *[np.setdiff1d(np.arange(32),v) for v in s['omitted_indices']]]
            direct=[]
            for idx in idxs:
                vals={k:score.gaussian_fid(v[idx],x[idx]) for k,v in data.items()}
                direct.append((vals['native_selected']-vals['native_stock'])-(vals['bf16_selected']-vals['bf16_stock']))
            paired=s['contrasts']['interaction']
            np.testing.assert_allclose([paired['delta'],*paired['deleted']],direct,atol=1e-9)
            with self.assertRaisesRegex(ValueError,'overlap'):
                score.holdout(self.roots,GRIDS,score.aliases(GRIDS),self.choice,train,['held SHA'])


if __name__=='__main__':
    unittest.main()
