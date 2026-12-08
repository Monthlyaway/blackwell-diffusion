"""CPU regressions for the physical head line search, portable feature proof and paired comparisons."""
from contextlib import nullcontext
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import sana_head_step_score as score
from sana_head_step_math import interpolate_head
from sana_public_velocity_fid import word_ids
from pixart_last_step_paired2000 import objhash


def write(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,allow_nan=False))


def fixture_driver(root):
    stock = torch.tensor([1.],dtype=torch.bfloat16)
    full = torch.tensor([1.03125],dtype=torch.bfloat16)
    return SimpleNamespace(ROOT=root,OUT=root/'out',seal=write,word_ids=word_ids,
             head_weights=lambda a:dict(weight=interpolate_head(stock,full,a),bias=stock),
             cap=SimpleNamespace(objhash=objhash,rgb_hash=lambda im:sha256(im.tobytes()).hexdigest()),
             local_marker=lambda stage,row:root/stage/'proof'/(row['filename']+'.json'),
             png=lambda split,arm,row: root/split/arm/(row['filename']+'.png'))


class PhysicalStepScoring(unittest.TestCase):
    def test_bf16_alias_and_actual_score_tie_break(self):
        d = fixture_driver(Path('/unused'))
        self.assertEqual([score.identify(d,a)[0] for a in (0.,.02,.25,.5,.98,1.)],
                         ['stock','stock','probe','half','full','full'])
        alphas = {**score.BASE,'probe':.25}
        for values,winner in [([3.,3.,3.,3.],'stock'),([4.,3.,3.,3.],'probe'),([4.,3.,2.,3.],'full')]:
            self.assertEqual(score.selected_arm(dict(zip(alphas,values,strict=True)),alphas),winner)

    def test_select_actual_png_when_feature_chord_predicts_improvement(self):
        rng = np.random.default_rng(77)
        real = rng.normal(size=(200,4))
        bank = dict(reference=real,stock=real+.25,full=real-.75,half=real+1.)
        # Chord crosses the real bank at .25. The actual quarter-step image features are worse than stock.
        unique = {'probe':real+1.5}
        with TemporaryDirectory() as tmp:
            d = fixture_driver(Path(tmp))
            d.rows = lambda _: list(range(200))
            for stage in ('fit/base','fit/probe'):
                write(d.OUT/stage/'render.json',{})
            def measured(d,stage,rows,roots,alphas,*,verify):
                return (bank,'base') if stage=='fit/base' else (unique,'probe')
            with patch.object(score,'bank',side_effect=measured):
                _,_,proposal = score.propose(d,{},verify=False)
                selected = score.select(d,{},verify=False)
                self.assertEqual(proposal['alias'],'probe')
                self.assertEqual(proposal['alpha'],.25)
                self.assertEqual(selected['winner'],'stock')
                self.assertGreater(selected['probe_actual_minus_chord'],0)
                with patch.object(score,'clock',side_effect=AssertionError('unneeded GPU timing')):
                    score.confirm(d,{})
                self.assertEqual(score.read(d.OUT/'confirmation.json')['new_quality_images'],0)

    def test_feature_archive_survives_source_cleanup_and_rejects_changed_bytes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = fixture_driver(root)
            labels = [dict(id=str(i),filename='image'+str(i),seed=i,reference_image=str(root/(str(i)+'.jpg')))
                      for i in range(2)]
            for r in labels:
                Path(r['reference_image']).write_bytes(r['id'].encode())
            refs = [score.digest(Path(r['reference_image'])) for r in labels]
            write(d.OUT/'protocol.json',dict(reference_sha256=dict(fit200=refs)))
            write(d.OUT/'implementation.json',dict(scorer={'mode':'clean'},timesteps=[5,3]))
            records, proofs = [], []
            stage = 'fit/base'
            for r in labels:
                path = d.png('fit','stock',r)
                path.parent.mkdir(parents=True,exist_ok=True)
                image = Image.new('RGB',(8,8),color=(r['seed'],1,2))
                image.save(path)
                records.append({**{k:r[k] for k in ('id','filename','seed')},
                                'path':str(path.relative_to(root)),'sha256':score.digest(path)})
                proof = d.local_marker(stage,r)
                write(proof,dict(row=objhash(r),images=dict(stock=records[-1]),observation=dict(rgb=d.cap.rgb_hash(image))))
                proofs.append(score.digest(proof))
            write(d.OUT/stage/'render.json',dict(stage=stage,heads={'stock':score.words(d,0)},
                  alphas={'stock':0},arms={'stock':records},rows_sha256=objhash(labels),schedule=[5,3],skipped=False,row_receipts=proofs))
            params = (d,stage,labels,{},dict(stock=0.))
            with patch.object(score,'policy',return_value={'mode':'clean'}), \
                 patch.object(score,'score_precision',return_value=nullcontext()),patch.object(score,'ImageEvaluator') as factory:
                factory.return_value.fid_features.return_value = np.zeros((2,2048),dtype=np.float32)
                expected, _ = score.bank(*params,verify=False)
                self.assertEqual(factory.return_value.fid_features.call_count,2)
                for item in records:
                    (root/item['path']).unlink()
                actual,_ = score.bank(*params,verify=True)
                self.assertEqual(factory.return_value.fid_features.call_count,2)
                np.testing.assert_array_equal(expected['stock'],actual['stock'])
                with (d.OUT/stage/'features.npz').open('ab') as handle:
                    handle.write(b'changed')
                with self.assertRaisesRegex(ValueError,'Different signed portable features'):
                    score.bank(*params,verify=True)

    def test_paired_category_deletion_and_full_alias(self):
        rows = [dict(id=str(i),category=str(i%10)) for i in range(100)]
        real = np.random.default_rng(919).normal(size=(100,6))
        shift = np.arange(100)[:,None]/100
        banks = dict(reference=real,stock=real+shift,full=real+.25*shift)
        result = score.statistics(banks,rows,'full')
        equal = result['contrasts']['selected_minus_full']
        self.assertEqual(equal['deleted'],[0.]*10)
        self.assertEqual(equal['t95'],[0.,0.])
        comparisons = result['contrasts']['selected_minus_stock']
        self.assertLess(comparisons['value'],0.)
        for i in range(10):
            take = np.asarray(result['groups']) != i
            self.assertEqual({r['category'] for r,k in zip(rows,take,strict=True) if not k},set(map(str,range(10))))
            alternate = score.gaussian_fid(banks['full'][take],real[take])-score.gaussian_fid(banks['stock'][take],real[take])
            self.assertAlmostEqual(alternate,comparisons['deleted'][i],places=8)

    def test_independent_clocks_require_matched_prompts_rotation_and_counts(self):
        rows = [dict(id=str(i)) for i in range(13)]
        alphas = dict(stock=0.,full=1.,selected=.25)
        units = list(alphas)
        item = dict(selection='sig',alphas=alphas,rows=[r['id'] for r in rows],
                    orders=[units[i%3:]+units[:i%3] for i in range(13)],
                    seconds={k:[float(v) for v in range(1,11)] for k in units},
                    warmup_seconds={k:[1.,2.,3.] for k in units})
        self.assertEqual(score.clock(item,rows,alphas,dict(selection='sig')),dict.fromkeys(units,5.5))
        for key,index in [('orders',0),('rows',0),('warmup_seconds','full'),('seconds','stock')]:
            invalid = deepcopy(item)
            invalid[key][index] = []
            with self.subTest(key=key),self.assertRaises(ValueError):
                score.clock(invalid,rows,alphas,dict(selection='sig'))


if __name__ == '__main__':
    unittest.main()
