"""CPU checks for the prospective scope comparison, interleaved timings and FID contrasts."""
from collections import Counter
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import pixart_scope_baselines400 as scope


class ScopeBaselines(unittest.TestCase):
    def test_frozen_control_scope_and_orders(self):
        plan,rows = scope.register()
        self.assertEqual(len(rows),400)
        self.assertEqual(set(plan['new']),{'bf16','svd32_kv_bf16'})
        metadata = scope.read(scope.CONFIG.with_name('layer_metadata.json'))
        self.assertEqual(len(metadata),280)
        self.assertEqual(sum(scope.protected_text_kv(k) for k in metadata),56)
        self.assertEqual({v['rank'] for v in metadata.values()},{32})
        order = scope.orders(rows,list(scope.NEW),'scope_baselines/generate')
        for category in {r['category'] for r in rows}:
            distribution = Counter(order[r['id']][0] for r in rows if r['category']==category)
            self.assertEqual(sorted(distribution.values()),[20,20])
        arms = plan['physical_arms']
        schedules = scope.timing_order(rows,arms)
        samples = {arm:[dict(id=r['id'],seed=r['seed'],seconds=float(1+j)) for r in rows[3:13]] for j,arm in enumerate(arms)}
        fake = dict(run='test',order=schedules,warmup=3,timed=10,samples=samples,
                    median_seconds={k:v[0]['seconds'] for k,v in samples.items()})
        for k in arms:
            positions = Counter(schedules[r['id']].index(k) for r in rows[3:13])
            self.assertLessEqual(max(positions.values())-min(positions.values()),1)
        scope.validate_timing(fake,arms,rows,'test',schedules)
        fake['samples']['bf16'][0]['seed']+=1
        with self.assertRaisesRegex(ValueError,'timing prompts'):
            scope.validate_timing(fake,arms,rows,'test',schedules)

    def test_all_contrasts_and_aliases(self):
        rng = np.random.default_rng(8)
        roles = dict(svd32='svd32',fid='svd32',kid='kid',bf16='bf16',svd32_kv_bf16='svd32_kv_bf16')
        banks = {name:rng.normal(size=(40,3)) for name in ['reference',*dict.fromkeys(roles.values())]}
        timings = dict(svd32=1.,kid=1.05,svd32_kv_bf16=1.1,bf16=1.6)
        labels = np.arange(40)%10
        score,pairs = scope.estimates(banks,roles,labels,timings)
        self.assertEqual(len(pairs),10)
        no_update = pairs['fid_minus_svd32']
        self.assertEqual(no_update['speedup_vs_control'],1)
        self.assertEqual(no_update['approximate_t95'],[0.,0.])
        p = pairs['kid_minus_bf16']
        self.assertAlmostEqual(p['delta'],score['kid']-score['bf16'])
        self.assertAlmostEqual(p['speedup_vs_control'],1.6/1.05)
        ix = labels!=0
        reference = scope.fid_terms(banks['kid'][ix],banks['reference'][ix])['fid']-scope.fid_terms(banks['bf16'][ix],banks['reference'][ix])['fid']
        self.assertAlmostEqual(reference,p['delete_group_deltas'][0])
        cache = {}
        options = dict(cache=cache,feature_ids={k:k for k in banks},group_hash='fixture')
        self.assertEqual(scope.estimates(banks,roles,labels,timings,**options),(score,pairs))
        with patch.object(scope,'fid_terms',side_effect=RuntimeError):
            self.assertEqual(scope.estimates(banks,roles,labels,timings,**options),(score,pairs))

    def test_only_two_controls_render_and_recover(self):
        rows = [dict(id=str(i),filename=str(i),seed=i,category='test') for i in range(4)]
        orders = scope.orders(rows,list(scope.NEW),'scope_baselines/generate')
        calls = []
        def ordinary(arm,row):
            calls.append((arm,row['id']))
            return Image.new('RGB',(1024,1024),'red')
        with tempfile.TemporaryDirectory() as tmp, patch.object(scope,'OUT',Path(tmp)):
            plan = dict(generation_order_sha256=scope.objhash(orders))
            digest = scope.render(ordinary,rows,plan,'id')
            self.assertEqual(set(calls),{(a,r['id']) for a in scope.NEW for r in rows})
            self.assertEqual(scope.render(ordinary,rows,plan,'id'),digest)
            self.assertEqual(len(calls),8)
            scope.image_path('bf16',rows[0]).unlink()
            self.assertEqual(scope.render(ordinary,rows,plan,'id'),digest)
            self.assertEqual(len(calls),10)


if __name__=='__main__':
    unittest.main()
