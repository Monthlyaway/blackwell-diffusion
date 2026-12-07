"""CPU fixtures for the common full-precision endpoint, with no production image accesses."""
from collections import Counter
from contextlib import ExitStack, nullcontext
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import common_bf16_baselines as b


class SupplementalBF16(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.parent = self.root/'results/pixart/terminal_fid_final5000_v1'
        self.folder = self.parent.parent/'common_bf16_final5000_v1'
        self.parent.mkdir(parents=True)
        self.folder.mkdir()
        for patcher in (patch.object(b,'ROOT',self.root),patch.object(b.native,'ROOT',self.root),
                        patch.dict(b.PARENTS,{'pixart':self.parent})):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.rows = [dict(id='id'+str(i),filename='f'+str(i),seed=i,prompt='p'+str(i),category='fixture',
                     reference_image=str(self.root/('r'+str(i)+'.jpg'))) for i in range(13)]
        for row in self.rows:
            Path(row['reference_image']).write_bytes(row['id'].encode())
        self.scorer = dict(mode='clean',device='cuda',tf32=False,batch_size=8)
        self.spec = dict(physical=dict(execution_kind='bf16'),scorer=self.scorer,reference_archive='fixture')
        b.save(self.folder/'protocol.json', self.spec)
        self.real = np.zeros((13,2048),np.float32)
        self.real[:,0] = np.arange(13)
        self.gen = self.real.copy()
        self.gen[:,1] = 1

    def bank(self,path,mat,paths,meta):
        path.parent.mkdir(exist_ok=True,parents=True)
        metadata = dict(self.scorer,**meta,image_hashes=[b.digest(p) for p in paths])
        np.savez(path,ids=[r['id'] for r in self.rows],features=mat,provenance=json.dumps(metadata))

    def test_no_route_until_parent_seals_or_full_measurement_is_authenticated(self):
        with self.assertRaises(FileNotFoundError):
            b.gate('pixart',self.rows)
        b.save(self.parent/'selection.json',dict(winner=None))
        end = dict(status='not_advanced',count=0,winner=None,selection_sha256=b.digest(self.parent/'selection.json'))
        b.save(self.parent/'completion.json',end)
        with patch.object(b.pix,'choose',return_value=None):
            self.assertEqual(b.gate('pixart',self.rows), (end,None))
            (self.parent/'bf16').mkdir()
            with self.assertRaisesRegex(ValueError,'Closed PixArt'):
                b.gate('pixart',self.rows)
        with patch.object(b,'parent_spec',return_value={}),patch.object(b.native,'gate',return_value=({}, {'svd':{}})),patch.dict(b.PARENTS,{'sana':self.parent}):
            b.save(self.parent/'completion.json',dict(status='measured'))
            with self.assertRaisesRegex(ValueError,'omitted'):
                b.gate('sana',self.rows)

    def test_inherit_pixart_scores_clock_images_and_reject_tampering(self):
        quality = self.parent/'bf16'
        selection = self.parent/'selection.json'
        b.save(selection,dict(winner='up'))
        b.save(self.parent/'design.json',dict(selection_sha256=b.digest(selection),archive_sha256='fixture',embeddings_sha256='encoded',
                   model='pixart',scoring=self.scorer,gpu='NVIDIA GeForce RTX 5090',winner='up'))
        ex = b.digest(self.parent/'design.json')
        b.save(quality/'config.json',dict(design_sha256=ex,arm='bf16',state_fingerprint=None,execution_kind='bf16'))
        b.save(quality/'manifest.json',self.rows)
        pngs = b.image_paths(quality/'images',self.rows)
        pngs[0].parent.mkdir()
        for p in pngs:
            p.write_bytes(p.name.encode())
        self.bank(quality/'features.npz',self.gen,pngs,dict(config_sha256=b.digest(quality/'config.json')))
        self.bank(self.parent/'real.npz',self.real,b.real_paths(self.rows),dict(source='MJHQ'))
        sha = b.digest(quality/'features.npz')
        fid = b.fid_terms(self.gen,self.real)['fid']
        b.save(quality/'fid.json',dict(design_sha256=ex,n=5000,features_sha256=sha,fid=fid))
        b.save(quality/'latency.json',dict(design_sha256=ex,warmup=3,batch_size=1,seconds=[.25]*10,median_seconds=.25))
        receipts = [dict(filename=r['filename'],seconds=.25,seed=r['seed'],includes_capture_hooks=False) for r in self.rows]
        (quality/'samples.jsonl').write_text('\n'.join(map(json.dumps,receipts))+'\n')
        end = dict(winner='up',controls={'bf16':dict(features_sha256=sha,median_seconds=.25,fid=fid)})
        b.save(self.parent/'completion.json',end)
        with patch.object(b,'pixart_embedding_hash',return_value='encoded'):
            result = b.inherited('pixart',self.spec,self.rows,self.rows,end,None)
            self.assertEqual(result['status'],'inherited')
            self.assertEqual(result['seconds'],[.25]*10)
            self.assertEqual(result['features_sha256'],sha)
            self.assertEqual(result['new_quality_images'],0)
            self.assertEqual(result['real_matrix_sha256'],hashlib.sha256(self.real.tobytes()).hexdigest())
            with self.assertRaisesRegex(ValueError,'raw|parent'):
                b.inherited('pixart',self.spec,self.rows,self.rows,dict(end,controls={'bf16':dict(features_sha256=sha,median_seconds=1.,fid=fid)}),None)
            pngs[-1].write_bytes(b'wrong pixel bytes')
            with self.assertRaisesRegex(ValueError,'image bytes'):
                b.inherited('pixart',self.spec,self.rows,self.rows,end,None)

    def test_verify_fresh_rows_and_dedicated_clock_without_gpu(self):
        b.save(self.parent/'completion.json',dict(status='not_advanced'))
        ex = dict(method='bf16',hardware='test')
        b.save(self.folder/'execution.json',ex)
        run = b.digest(self.folder/'execution.json')
        pngs = b.image_paths(self.folder/'images/bf16',self.rows)
        pngs[0].parent.mkdir(parents=True)
        traces = []
        for r,p in zip(self.rows,pngs,strict=True):
            p.write_bytes(r['id'].encode())
            rf = self.folder/'rows'/(r['filename']+'.json')
            b.save(rf,dict(id=r['id'],seed=r['seed'],order=['bf16'],run=run,images={'bf16':b.digest(p)}))
            traces.append(b.digest(rf))
        self.bank(self.folder/'features/bf16.npz',self.gen,pngs,dict(source='bf16',run=run,ordered_receipts_sha256=b.images.objhash(traces)))
        self.bank(self.folder/'features/reference.npz',self.real,b.real_paths(self.rows),dict(source='real MJHQ'))
        samples = [dict(id=r['id'],seed=r['seed'],seconds=.2) for r in self.rows[3:]]
        clock = dict(run=run,warmup=3,timed=10,order=b.images.timing_order(self.rows,['bf16']),samples={'bf16':samples},median_seconds={'bf16':.2})
        b.save(self.folder/'latency.json',clock)
        with patch.object(b,'execution',return_value=ex),patch.object(b,'BF16Pipeline',side_effect=AssertionError('unexpected GPU')):
            result=b.fresh('pixart',self.spec,self.rows,self.rows,generate=False)
            self.assertAlmostEqual(result['fid'],1.)
            self.assertEqual(result['status'],'measured')
            self.assertEqual(result['physical'],self.spec['physical'])
            samples.reverse()
            b.save(self.folder/'latency.json',clock)
            with self.assertRaisesRegex(ValueError,'paired timing prompts'):
                b.fresh('pixart',self.spec,self.rows,self.rows,generate=False)
            samples.reverse()
            b.save(self.folder/'latency.json',clock)
            pngs[4].unlink()
            with self.assertRaisesRegex(ValueError,'image or receipt'):
                b.fresh('pixart',self.spec,self.rows,self.rows,generate=False)

    def test_interrupted_fresh_endpoint_resumes_only_missing_rows(self):
        b.save(self.parent/'completion.json',dict(status='not_advanced'))
        spec = dict(self.spec,physical={'encoder_override':None},generator_tf32={'matmul':False,'cudnn':True})
        calls = Counter()
        interrupted = [self.rows[3]['id']]
        class Pipeline:
            def activate(self,arm):
                self.arm = arm

            def image(self,arm,row):
                if interrupted == [row['id']]:
                    raise RuntimeError('intentional interruption')
                calls[row['id']] += 1
                return Image.new('RGB',(1024,1024),(row['seed'],0,0))

        class Scorer:
            def fid_features(self,paths):
                features = np.zeros((len(paths),2048),np.float32)
                features[:,0] = float(paths[0].suffix=='.png')
                return features

        with ExitStack() as scope:
            for obj,name,value in [
                (b.native.flux,'exclusive',lambda:None),(b.images,'exclusive',lambda:None),
                (b,'encode_manifest',lambda *args,**kwargs:None), (b,'execution',lambda *a:{'test':'frozen'}),
                (b.torch.cuda,'get_device_capability',lambda:(12,0)),
                (b.torch.cuda,'get_device_name',lambda:'NVIDIA RTX 5090'),(b.torch.cuda,'synchronize',lambda:None),
                (b.torch.cuda,'empty_cache',lambda:None),(b,'BF16Pipeline',lambda model:Pipeline()),
                (b,'ImageEvaluator',lambda **kwargs: Scorer()),(b.images,'score_precision',nullcontext)]:
                scope.enter_context(patch.object(obj,name,value))
            with self.assertRaisesRegex(RuntimeError,'intentional'):
                b.fresh('pixart',spec,self.rows,self.rows,True)
            self.assertEqual(sum(calls.values()),3)
            interrupted.clear()
            result = b.fresh('pixart',spec,self.rows,self.rows,True)
            self.assertEqual(sum(calls.values()),len(self.rows)+13)
            self.assertAlmostEqual(result['fid'],1.)
            self.assertEqual(result,b.fresh('pixart',spec,self.rows,self.rows,False))
            self.assertEqual(sum(calls.values()),len(self.rows)+13)

    def test_bitwise_distinct_real_features_preserve_parent_score_and_rescore(self):
        feature=self.folder/'features/bf16.npz'
        self.bank(feature,self.gen,b.real_paths(self.rows),dict(source='bf16'))
        result=dict(real_matrix_sha256=b.native.array_hash(self.real),fid=b.fid_terms(self.gen,self.real)['fid'],
                    feature_path=b.relative(feature),features_sha256=b.digest(feature))
        self.assertIsNone(b.canonical_check(self.rows,result,self.scorer))
        upstream=self.root/'results/pixart/masked_kv_final5000_v1'
        bank = upstream/'ordinary/features/reference.npz'
        real=self.real.copy()
        real[:,1]=3
        self.bank(bank,real,b.real_paths(self.rows),dict(source='reference'))
        b.save(upstream/'confirmation.json',{'feature_sha256':{'reference':b.digest(bank)}})
        b.save(upstream/'completion.json',dict(status='measured',n=len(self.rows),confirmation_sha256=b.digest(upstream/'confirmation.json')))
        canonical=b.canonical_check(self.rows,result,self.scorer)
        self.assertAlmostEqual(canonical['ordinary_fid'],1.)
        self.assertAlmostEqual(canonical['canonical_fid'],4.)
        self.assertNotEqual(canonical['ordinary_real_matrix_sha256'],canonical['canonical_real_matrix_sha256'])
        b.save(upstream/'confirmation.json',{'feature_sha256':{'reference':'bad'}})
        with self.assertRaisesRegex(ValueError,'canonical reference study'):
            b.canonical_check(self.rows,result,self.scorer)

    def test_wrong_batch_timing_or_forged_median(self):
        for seq,med in [([1.]*9,1.),([1.]*10,2.),([1.]*9+[float('nan')],1.),([True]*10,1.)]:
            with self.subTest(seq=seq,med=med), self.assertRaises(ValueError):
                b.check_clock(seq,med)


if __name__=='__main__':
    unittest.main()
