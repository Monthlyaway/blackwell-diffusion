"""CPU tests use fabricated archives and rows only; no final images or features are loaded."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.stats import t

import sana_ff_up_final_score as scores


class FinalScoreTests(unittest.TestCase):
    def setUp(self):
        self.enter = self.enterContext
        self.root = Path(self.enter(TemporaryDirectory()))
        self.out = self.root/'campaign'
        self.donor = self.root/'donor'
        self.out.mkdir()
        self.donor.mkdir()
        self.enter(patch.object(scores,'ROOT',self.root))
        self.enter(patch.object(scores,'OUT',self.out))
        self.enter(patch.object(scores.donor,'OUT',self.donor))
        self.rows = [dict(id=f'fake-{i}',filename=f'file-{i}',seed=i+80,category='mock') for i in range(3)]
        self.embeddings = [f'embedding-{i}' for i in range(len(self.rows))]
        self.refs = [f'jpeg-{i}' for i in range(len(self.rows))]
        self.plan = dict(scorer=dict(mode='clean',tf32=False),physical=dict(released='release'),
                         group_assignments_sha256='groups',reference_sha256=scores.objhash(self.refs),
                         common_protocol_sha256='common',gpu='NVIDIA GeForce RTX 5090',selected_words='words',
                         selected_file='up',selection='selection')
        self.enter(patch.object(scores,'open_gate'))
        self.enter(patch.object(scores,'inputs',return_value=(np.array([0,1,2]),self.refs,self.embeddings)))

    def save(self,path,doc):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(doc,sort_keys=True))
        return scores.digest(path)

    def png(self,path,i):
        path.parent.mkdir(parents=True,exist_ok=True)
        Image.new('RGB',(1024,1024),(i,2*i,4*i)).save(path,'PNG')
        return scores.digest(path)

    def npz(self,path,ids,metadata):
        path.parent.mkdir(parents=True,exist_ok=True)
        np.savez(path,ids=np.array(ids),features=np.zeros((len(ids),2048),np.float32),provenance=json.dumps(metadata))
        return scores.digest(path)

    def make_donor(self):
        # All donor artifacts, including both archives and completion marker, reside under a tempdir.
        root = self.donor
        p = dict(n=len(self.rows),manifest_sha256=scores.MANIFEST_SHA,ordered_rows_sha256=scores.objhash(self.rows),
                 **{k:self.plan[k] for k in ('group_assignments_sha256','reference_sha256','common_protocol_sha256')})
        self.plan['stock_protocol_sha256'] = self.save(root/'protocol.json',p)
        allocation = dict(arms=['stock'],advance=False,physical={'stock':'release'},protocol_sha256=self.plan['stock_protocol_sha256'])
        self.plan['stock_decision_sha256'] = self.save(root/'decision.json',allocation)
        ex = dict(arms=['stock'],physical=allocation['physical'],protocol_sha256=self.plan['stock_protocol_sha256'],
                  decision_sha256=self.plan['stock_decision_sha256'],references_sha256=self.plan['reference_sha256'],
                  embeddings_sha256=scores.objhash(self.embeddings),gpu=self.plan['gpu'])
        run = self.save(root/'execution.json',ex)
        folder = root/'ordinary'
        row_hashes,images = [],[]
        for i,row in enumerate(self.rows):
            png = folder/'images/stock'/(row['filename']+'.png')
            image = self.png(png,i)
            images.append(image)
            rec = dict(run=run,id=row['id'],seed=row['seed'],order=['stock'],images={'stock':image})
            row_hashes.append(self.save(folder/'rows'/(row['filename']+'.json'),rec))
        receipt = scores.objhash(row_hashes)
        archives = {arm:self.npz(folder/'features'/(arm+'.npz'),[r['id'] for r in self.rows],
                                 dict(self.plan['scorer'],run=run,source=arm,ordered_receipts_sha256=receipt,image_hashes=hashes))
                    for arm,hashes in [('stock',images),('reference',self.refs)]}
        confirmation = dict(run=run,n=len(self.rows),arms=['stock'],physical=allocation['physical'],feature_sha256=archives,
                            decision_sha256=self.plan['stock_decision_sha256'],rows_sha256=receipt,
                            order_sha256=scores.objhash({r['id']:['stock'] for r in self.rows}))
        c = self.save(root/'confirmation.json',confirmation)
        e = self.save(root/'completion.json',dict(run=run,n=len(self.rows),unique_arms=1,status='measured',confirmation_sha256=c))
        (root/'verified.sha256').write_text(e+'  donor/completion.json\n')
        self.enter(patch.object(scores,'donor_runtime',return_value=dict(release='release')))

    def test_closed_gate_never_opens_donor(self):
        with patch.object(scores,'open_gate',side_effect=ValueError('closed')),patch.object(scores,'donor_sources') as donor:
            with self.assertRaisesRegex(ValueError,'closed'):
                scores.stock_policy(self.rows,self.plan)
            donor.assert_not_called()
            scores.inputs.assert_not_called()

    def test_signed_stock_only_donor_reused_without_scoring(self):
        self.make_donor()
        with patch.object(scores,'statistics',side_effect=AssertionError('early FID')):
            choice = scores.stock_policy(self.rows,self.plan)
        self.assertTrue(choice['reuse'])
        self.assertEqual(choice['stock']['sha256'],scores.digest(self.root/choice['stock']['path']))
        self.assertEqual(choice['reference']['sha256'],scores.digest(self.root/choice['reference']['path']))
        self.assertEqual(choice['proof']['embeddings'],scores.objhash(self.embeddings))

    def test_missing_reference_means_two_fresh_arms(self):
        self.make_donor()
        (self.donor/'ordinary/features/reference.npz').unlink()
        choice = scores.stock_policy(self.rows,self.plan)
        self.assertFalse(choice['reuse'])
        self.assertIsNone(choice['stock'])
        self.assertIsNone(choice['reference'])
        self.assertIn('reference.npz',choice['reason'])

    def test_tampered_donor_png_and_row_seed_are_rejected(self):
        self.make_donor()
        png = self.donor/'ordinary/images/stock/file-0.png'
        original = png.read_bytes()
        png.write_bytes(original+b'changed')
        self.assertIn('Wrong donor row',scores.stock_policy(self.rows,self.plan)['reason'])
        png.write_bytes(original)
        marker = self.donor/'ordinary/rows/file-0.json'
        self.save(marker,dict(scores.read(marker),seed=-1))
        self.assertIn('Wrong donor row',scores.stock_policy(self.rows,self.plan)['reason'])

    def test_incompatible_runtime_means_two_fresh_arms_and_allocation_stays_frozen(self):
        self.make_donor()
        with patch.object(scores,'donor_runtime',side_effect=ValueError('sampler mismatch')):
            choice = scores.stock_policy(self.rows,self.plan)
        self.assertFalse(choice['reuse'])
        self.assertIn('sampler mismatch',choice['reason'])
        self.save(self.out/'execution.json',dict(choice=choice,protocol=self.save(self.out/'protocol.json',self.plan),
                                                decision=self.save(self.out/'decision.json',{})))
        with patch.object(scores,'donor_sources',side_effect=AssertionError('cannot reallocate')):
            self.assertEqual(scores.stock_policy(self.rows,self.plan),choice)

    def test_trace_seed_png_and_feature_ids_checked(self):
        from sana_ff_up_final5000 import route
        for i,(row,embedding) in enumerate(zip(self.rows,self.embeddings,strict=True)):
            png = self.out/'ordinary/images/selected'/(row['filename']+'.png')
            record = dict(run='test-run',arm='selected',seed=row['seed'],id=row['id'],embedding=embedding,
                          png=self.png(png,i),trace=route('selected'))
            self.save(self.out/'ordinary/rows/selected'/(row['filename']+'.json'),record)
        _,images,receipt = scores.fresh_rows(self.rows,self.embeddings,'test-run','selected')
        self.assertEqual(len(images),3)
        meta = dict(self.plan['scorer'],run='test-run',ordered_receipts_sha256=receipt,image_hashes=images)
        path = self.root/'temp.npz'
        sha = self.npz(path,[r['id'] for r in reversed(self.rows)],meta)
        with self.assertRaisesRegex(ValueError,'Feature rows'):
            scores.feature(path,self.rows,sha,meta)
        marker = self.out/'ordinary/rows/selected/file-2.json'
        self.save(marker,dict(scores.read(marker),trace=route('stock')))
        with self.assertRaisesRegex(ValueError,'Unbound generated PNG'):
            scores.fresh_rows(self.rows,self.embeddings,'test-run','selected')

    def test_missing_replay_feature_does_not_construct_gpu_extractor(self):
        with patch.object(scores.fit.cap,'ImageEvaluator') as gpu:
            with self.assertRaisesRegex(ValueError,'Missing frozen feature'):
                scores.fresh_feature(self.rows,[],[],'selected','run',self.plan,'rows','physical',None,True)
            gpu.assert_not_called()

    def test_no_quality_before_last_cache_is_valid(self):
        choice = dict(reuse=False)
        run = self.save(self.out/'execution.json',dict(protocol=self.save(self.out/'protocol.json',self.plan),
            decision=self.save(self.out/'decision.json',{}),choice=choice,arms=list(scores.ARMS),
            selected_words='words',embeddings=scores.objhash(self.embeddings)))
        for row in self.rows:
            row['reference_image']='mock.jpeg'
        self.save(self.out/'ordinary/completion.json',dict(run=run,n=3,arms=list(scores.ARMS),
                                                          ordered_receipts={a:'rows' for a in scores.ARMS}))
        entries = iter([(object(),{}),(object(),{}),ValueError('reference extraction failed')])
        with patch.object(scores,'fresh_rows',return_value=([],[],'rows')),patch.object(scores,'fresh_feature',side_effect=entries),\
                patch.object(scores,'statistics') as measure:
            with self.assertRaisesRegex(ValueError,'reference extraction failed'):
                scores.evaluate(self.rows,self.plan,choice,run,replay=False)
            measure.assert_not_called()
        self.assertFalse((self.out/'quality.json').exists())

    def test_two_fresh_archives_and_quality_replay_are_cpu_reproducible(self):
        from contextlib import nullcontext
        from sana_ff_up_final5000 import route
        rows = [dict(id=str(i),filename=f'f{i}',seed=90+i,reference_image=str(self.root/f'{i}.jpg'))
                for i in range(20)]
        labels = np.arange(len(rows))%10
        for i,row in enumerate(rows):
            Image.new('RGB',(2,2),(i,0,0)).save(row['reference_image'])
        refs = [scores.digest(Path(r['reference_image'])) for r in rows]
        embeds = ['e'+r['id'] for r in rows]
        self.plan.update(reference_sha256=scores.objhash(refs),scorer=dict(mode='clean',tf32=False,batch_size=8))
        choice = dict(reuse=False,stock=None,reference=None,reason='absent',proof={})
        run = self.save(self.out/'execution.json',dict(protocol=self.save(self.out/'protocol.json',self.plan),
            decision=self.save(self.out/'decision.json',{}),choice=choice,arms=list(scores.ARMS),
            selected_words='words',embeddings=scores.objhash(embeds)))
        receipts = {}
        for arm in scores.ARMS:
            hashes = []
            for i,(row,emb) in enumerate(zip(rows,embeds,strict=True)):
                image = self.out/'ordinary/images'/arm/(row['filename']+'.png')
                png = self.png(image,i+int(arm=='selected'))
                item = dict(id=row['id'],seed=row['seed'],arm=arm,embedding=emb,png=png,trace=route(arm),run=run)
                hashes.append(self.save(self.out/'ordinary/rows'/arm/(row['filename']+'.json'),item))
            receipts[arm] = scores.objhash(hashes)
        self.save(self.out/'ordinary/completion.json',dict(run=run,n=len(rows),arms=list(scores.ARMS),ordered_receipts=receipts))
        self.enter(patch.object(scores,'inputs',return_value=(labels,refs,embeds)))
        self.enter(patch.object(scores.fit.cap,'score_precision',return_value=nullcontext()))
        def extract(files):
            x = np.zeros((len(files),2048),dtype=np.float32)
            for i,file in enumerate(files):
                with Image.open(file) as image:
                    x[i,:2] = image.getpixel((0,0))[:2]
            return x
        # Only two synthetic feature columns contain signal. Exercise both high-N FID methods
        # on that exact covariance support without a 2048-dimensional zero eigensystem.
        stats = scores.statistics
        self.enter(patch.object(scores,'statistics',side_effect=lambda b,r,g:stats({a:x[:,:2] for a,x in b.items()},r[:,:2],g)))
        with patch.object(scores.fit.cap,'ImageEvaluator') as evaluator:
            evaluator.return_value.fid_features.side_effect = extract
            report = scores.evaluate(rows,self.plan,choice,run,replay=False)
            self.assertEqual(evaluator.return_value.fid_features.call_count,3)
        self.assertEqual(report['n'],len(rows))
        self.assertEqual(report['delta'],report['scores']['selected']['fid']-report['scores']['stock']['fid'])
        self.assertEqual(set(report['features']),{'stock','selected','reference'})
        with patch.object(scores.fit.cap,'ImageEvaluator',side_effect=AssertionError('called CUDA in replay')):
            self.assertEqual(scores.evaluate(rows,self.plan,choice,run,replay=True),report)
            (self.root/report['features']['selected']['path']).unlink()
            with self.assertRaisesRegex(ValueError,'Missing frozen feature'):
                scores.evaluate(rows,self.plan,choice,run,replay=True)

    def test_groups_and_paired_fids_against_independent_row_factor_arithmetic(self):
        rows = [dict(id=f'{c}/{i}',category=str(c)) for c in range(10) for i in range(500)]
        labels = scores.balanced_groups(rows)
        for g in range(10):
            counts = np.bincount([int(row['category']) for row,i in zip(rows,labels,strict=True) if g == i])
            np.testing.assert_array_equal(counts,[50]*10)
        rows[-1]['category'] = 'extra'
        with self.assertRaises(ValueError):
            scores.balanced_groups(rows)
        rng = np.random.default_rng(10)
        labels = np.arange(80)%10
        real = rng.normal(size=(len(labels),5)).astype(np.float32)
        stock = real + rng.normal(size=real.shape).astype(np.float32)
        selected = .7*real+.3*stock
        result = scores.statistics(dict(stock=stock,selected=selected),real,labels)
        def delta(where):
            return scores.gaussian_fid(selected[where],real[where])-scores.gaussian_fid(stock[where],real[where])
        d = delta(slice(None))
        drops = np.array([delta(labels != i) for i in range(10)])
        self.assertLess(d,0)
        self.assertAlmostEqual(result['delta'],d)
        np.testing.assert_allclose(result['deleted'],drops)
        width = t.ppf(.975,9)*np.std(drops,ddof=1)*9/np.sqrt(10)
        np.testing.assert_allclose(result['t95'],[d-width,d+width])


if __name__ == '__main__':
    unittest.main()
