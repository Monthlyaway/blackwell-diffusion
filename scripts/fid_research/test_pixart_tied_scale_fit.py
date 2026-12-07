"""CPU checks for the physical tied move, fixed paired intervals and resumable PNG features."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.stats import t
import torch

import pixart_tied_scale_fit as study


class TiedScaleStudy(unittest.TestCase):
    def test_exact_row_next_bytes_and_budget(self):
        # Boundaries, asymmetrical ULP at 1.0, and tied rankings across output rows.
        raw = torch.tensor([[0,1,56,126]]*128,dtype=torch.uint8)
        original = raw.view(study.FP8)
        g = torch.zeros((128,4),dtype=torch.float64)
        g[:2] = torch.tensor([8,4,-6,0])
        g[2] = torch.tensor([1,0,2,1])
        for f in [0,.01,.1,1]:
            actual = study.tied_weight(original,g,f)
            all_bytes = []
            for row,derivative in zip(raw.numpy().astype(int),g.numpy(),strict=True):
                candidates = [np.where(row==0,0,np.clip(row+j,1,126)).astype('uint8') for j in (-1,1)]
                profits = [-np.dot(derivative,(torch.from_numpy(p).view(study.FP8).double()-
                          torch.from_numpy(row.astype('uint8')).view(study.FP8).double()).numpy()) for p in candidates]
                pick = int(np.argmax(profits))
                all_bytes.append((profits[pick],candidates[pick]))
            expected = raw.clone()
            limit = max(1,int(128*f)) if f else 0
            for i in sorted(range(len(raw)),key=lambda k:-all_bytes[k][0])[:limit]:
                if all_bytes[i][0]>0:
                    expected[i] = torch.from_numpy(all_bytes[i][1])
            self.assertTrue(torch.equal(actual.view(torch.uint8),expected))
            stats = study.weight_stats(actual,original,g)
            self.assertEqual(stats['changed_bytes'],int((expected!=raw).sum()))
            self.assertEqual(stats['changed_rows'],int((expected!=raw).any(1).sum()))
            self.assertEqual(stats['changed_bytes'],stats['bytes_up']+stats['bytes_down'])
        # Equal best gains at rows 0 and 1, stable row order.
        g[2].zero_()
        self.assertEqual((study.tied_weight(original,g,.01).view(torch.uint8)!=raw).any(1).nonzero().flatten().tolist(),[0])
        with self.assertRaises(ValueError):
            study.tied_weight(torch.full((2,2),127,dtype=torch.uint8).view(study.FP8),torch.ones((2,2)),.1)

    def test_development_differences_and_identity(self):
        dev = [dict(category=str(j%10)) for j in range(160)]
        labels = study.delete_groups(dev)
        rng = np.random.default_rng(12)
        ref = rng.normal(size=(160,3))
        raw = rng.normal(size=(160,3))
        mats = dict(raw=raw,svd32=raw.copy(),tied=raw*.91)
        scores,pairs = study.compare(mats,ref,labels)
        self.assertEqual(pairs['tied_minus_raw'],pairs['tied_minus_svd32'])
        for term in ('fid','kid'):
            self.assertEqual(pairs['raw_minus_svd32'][term]['approximate_t95'],[0,0])
            expected = scores['tied'][term]-scores['raw'][term]
            stat = pairs['tied_minus_raw'][term]
            margin = t.ppf(.975,7)*np.std(stat['delete_group_deltas'],ddof=0)*np.sqrt(7)
            np.testing.assert_allclose(stat['approximate_t95'],[expected-margin,expected+margin])
        dev[0]['category']='z'
        with self.assertRaises(ValueError):
            study.delete_groups(dev)

    def test_native_png_resume_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/'prefix.pt'
            study.save_tensors(path,{'capture':True})
            feature = np.arange(2048,dtype=np.float32)
            image = Image.new('RGB',(1024,1024),'red')
            class Evaluator:
                def fid_features(self,inputs):
                    with Image.open(inputs[0]) as actual:
                        np.testing.assert_array_equal(actual,image)
                    return feature[None]
            args = (None,Evaluator(),[dict(id='row')],[0],{0:(path,study.digest(path),feature)},
                    torch.tensor([2.]).to(study.FP8),torch.tensor([1.]).to(study.FP8),'run')
            from contextlib import nullcontext
            with patch.object(study,'OUT',root), patch.object(study,'score_precision',nullcontext), patch.object(study,'replay_scales',return_value=(image,feature)) as replay:
                actual = study.native_bank(*args)
                np.testing.assert_array_equal(study.native_bank(*args),actual)
                replay.assert_called_once()
                png, = root.glob('features/*/*.png')
                png.write_bytes(b'bad')
                with self.assertRaises(ValueError):
                    study.native_bank(*args)


if __name__=='__main__':
    unittest.main()
