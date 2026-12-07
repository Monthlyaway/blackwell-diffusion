"""CPU checks of passive FID image cotangent capture and exact persisted inputs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import pixart_cache_center_vjp as cache


class CenterVJPTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.parent = Path(temp.name)/'parent'
        self.cache = Path(temp.name)/'archive'
        self.enterContext(patch.object(cache, 'PARENT', self.parent))
        self.enterContext(patch.object(cache, 'CACHE', self.cache))
        self.folder = self.parent/'fit'
        for dirname in ('rows', 'captures', 'images', 'gradients'):
            (self.folder/dirname).mkdir(parents=True)
        self.png = self.folder/'images/a.png'
        self.png.write_bytes(b'synthetic png')
        trace = self.folder/'captures/a.pt'
        trace.write_bytes(b'synthetic trace')
        rows = [dict(filename='a' if i==0 else str(i),id=str(i),seed=i) for i in range(40)]
        impl = self.parent/'implementation.json'
        impl.write_text('{}')
        (self.parent/'fit.json').write_text(json.dumps(rows))
        (self.parent/'fit_center_features.json').write_text('{}')
        execution = self.folder/'execution.json'
        execution.write_text(json.dumps(dict(mode='fit',rows=[r['id'] for r in rows],impl=cache.digest(impl))))
        self.source = dict(run=cache.digest(execution),id='0',seed=0,trace=cache.digest(trace),png=cache.digest(self.png))
        (self.folder/'rows/a.json').write_text(json.dumps(self.source))
        self.x = torch.zeros(1,4,128,128,dtype=torch.bfloat16)
        self.feature = np.ones(2048, dtype=np.float32)
        self.cot = np.linspace(-1., 1., 2048, dtype=np.float64)
        self.dx = torch.ones_like(self.x, dtype=torch.float32)
        self.audit = dict(exact_rgb=True,latent_cotangent_norm=float(self.dx.norm()))
        self.answer = self.dx, self.audit
        self.observe = cache.observer(lambda *a: self.answer)
        self.args = (None,None,None,self.x,self.png,self.feature,self.cot)
        self.grad = self.folder/'gradients/a.json'
        self.grad_record = dict(**self.source, image_audit=self.audit,
             feature=cache.sha_tensor(torch.from_numpy(self.feature)),cotangent=cache.sha_tensor(torch.from_numpy(self.cot)))

    def test_passthrough_and_authenticated_exact_retrieval(self):
        self.assertIsNone(cache.read_center_vjp(self.png,self.x,self.feature))
        self.assertIs(self.observe(*self.args),self.answer)
        with self.assertRaises(FileNotFoundError):
            cache.read_feature_cotangent('a')
        self.grad.write_text(json.dumps(self.grad_record))
        dx, c, audit = cache.read_center_vjp(self.png,self.x,self.feature,self.cot)
        self.assertTrue(torch.equal(dx,self.dx))
        self.assertTrue(np.array_equal(c,self.cot))
        self.assertTrue(np.array_equal(c,cache.read_feature_cotangent('a')))
        self.assertEqual(audit,self.audit)
        frozen = cache.digest(self.cache/'a.pt')
        self.observe(*self.args)
        self.assertEqual(frozen,cache.digest(self.cache/'a.pt'))
        self.dx[0,0,0,0] += 1
        with self.assertRaisesRegex(ValueError,'changed on retry'):
            self.observe(*self.args)
        self.assertEqual(frozen,cache.digest(self.cache/'a.pt'))

    def test_reject_mismatched_inputs_reference_and_corrupt_bytes(self):
        self.observe(*self.args)
        self.grad.write_text(json.dumps(self.grad_record))
        for args in ((self.x+1,self.feature,self.cot),(self.x,self.feature+1,self.cot),(self.x,self.feature,self.cot+.01)):
            with self.assertRaisesRegex(ValueError,'Caller supplied'):
                cache.read_center_vjp(self.png,*args)
        with self.assertRaises(ValueError):
            cache.read_feature_cotangent('../a')
        self.grad.write_text(json.dumps(dict(self.grad_record,cotangent='wrong')))
        with self.assertRaisesRegex(ValueError,'original gradient'):
            cache.read_feature_cotangent('a')
        self.grad.write_text(json.dumps(self.grad_record))
        p = self.cache/'a.pt'
        data = cache.load_tensors(p)
        data['dx'].mul_(2)
        torch.save(data,p)
        with self.assertRaisesRegex(ValueError,'Corrupt'):
            cache.read_feature_cotangent('a')
        self.png.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'parent execution'):
            cache.read_feature_cotangent('a')


if __name__ == '__main__':
    unittest.main()
