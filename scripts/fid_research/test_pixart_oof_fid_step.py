"""CPU checks for fold-specific differentiation, held-out step selection and native refit identity."""
from collections import Counter
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import pixart_oof_fid_step as m


class CrossFittedStep(unittest.TestCase):
    def test_balanced_complete_and_reproducible(self):
        rows = [dict(id=str(i),category=str(i%10)) for i in range(400)]
        folds = m.split_rows(rows)
        self.assertEqual(sorted(folds[0]+folds[1]),list(range(400)))
        for fold in folds:
            self.assertEqual(sorted(Counter(rows[i]['category'] for i in fold).values()),[20]*10)
        shuffled = list(reversed(rows))
        also = m.split_rows(shuffled)
        for a,b in zip(folds,also,strict=True):
            self.assertEqual({rows[i]['id'] for i in a},{shuffled[i]['id'] for i in b})
        rows[-1]['id']=rows[0]['id']
        with self.assertRaisesRegex(ValueError,'different training rows'):
            m.split_rows(rows)

    def test_fold_gradient_never_sees_opposite_rows(self):
        rows = [dict(id=f'img-{i}') for i in range(6)]
        train = [1,3,4]
        x = np.random.default_rng(3).normal(size=(6,11)).astype('f')
        real = np.random.default_rng(4).normal(size=(12,11)).astype('f')
        _,own = m.fid_cotangent(x[train],real)
        _,wrong = m.fid_cotangent(x,real)
        self.assertFalse(np.allclose(own,wrong[train]))
        original = torch.ones((1152,32),dtype=torch.bfloat16)
        calls = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = {}
            # Excluded rows have no capture files and cannot be used by a fold's VJP callback.
            for i in train:
                p = root/f'{i}.pt'
                m.save_tensors(p,{'ix':i})
                entries[i] = (p,m.digest(p),x[i])
            def backward(pipe,cap,weight,gpu,cpu,cot,feature):
                i = cap['ix']
                calls.append(i)
                np.testing.assert_array_equal(cot,own[train.index(i)])
                np.testing.assert_array_equal(feature,x[i])
                return torch.ones((1152,32)),torch.eye(32),dict(capture_up_exact=True)
            folder = root/'fold0'
            with patch.object(m,'up_vjp',side_effect=backward):
                first = m.fit_direction(None,None,None,rows,train,entries,real,original,0.1,folder,'fixture')
            self.assertEqual(calls,train)
            with patch.object(m,'up_vjp',side_effect=AssertionError('duplicate physical VJP')):
                second = m.fit_direction(None,None,None,rows,train,entries,real,original,0.1,folder,'fixture')
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(first,second,strict=True)))
            g = folder/'gradients'/entries[train[0]][0].name
            obj = m.load_tensors(g)
            obj['cotangent_sha256']=m.sha_tensor(torch.from_numpy(wrong[train[0]]))
            m.save_tensors(g,obj)
            with self.assertRaisesRegex(ValueError,'identity changed'):
                m.fit_direction(None,None,None,rows,train,entries,real,original,0.1,folder,'fixture')

    def test_choose_fold_mean_and_first_min_with_zero(self):
        f = list(m.FRACTIONS)
        def build(values):
            return [dict(fraction=v,validation_fid200_to_2500=n) for v,n in zip(f,values)]
        winner,means = m.select_step([build([9,7,6,7,3]),build([1,8,2,6,10])])
        self.assertEqual(winner,2)
        self.assertEqual(means,[5,7.5,4,6.5,6.5])
        winner,_ = m.select_step([build([10,11,8,8,11]),build([10,9,12,12,9])])
        self.assertEqual(winner,0)
        with self.assertRaises(ValueError):
            m.select_step([build([1,2,3,4,np.nan]),build([0]*5)])

    def test_refit_freeze_and_alias_reuse(self):
        base = torch.zeros((2,2),dtype=torch.bfloat16)
        full = base+1
        changed = base+2
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'frozen.safetensors'
            first = m.freeze(p,base,base,m.sha_tensor(base))
            self.assertEqual(m.freeze(p,base,base,m.sha_tensor(base)),first)
            with self.assertRaisesRegex(ValueError,'Frozen OOF checkpoint'):
                m.freeze(p,base,full,m.sha_tensor(full))
            with self.assertRaisesRegex(ValueError,'registered physical'):
                m.freeze(p,base,changed,m.sha_tensor(full))
        entries = {0:(None,None,np.ones(3))}
        with patch.object(m,'checked_saved_features',return_value='raw') as archive, patch.object(m,'rendered_bank',return_value='fresh') as replay:
            zero,where = m.dev_bank(None,None,base,base,full,[],[0],entries,'full','new')
            np.testing.assert_array_equal(zero,[[1,1,1]])
            self.assertEqual(where,'original_capture')
            self.assertEqual(m.dev_bank(None,None,full.clone(),base,full,[],[0],entries,'full','new'),('raw','full_training_winner_archive'))
            self.assertEqual(m.dev_bank(None,None,changed,base,full,[],[0],entries,'full','new'),('fresh','new_frozen_replay'))
            archive.assert_called_once()
            replay.assert_called_once()

    def test_opposite_fold_only_and_scatter_to_original_order(self):
        rng = np.random.default_rng(3)
        rows = [dict(id=f'row-{i}') for i in range(4)]
        origin = torch.arange(4,dtype=torch.bfloat16)
        halves = [[0,3],[1,2]]
        weights = [[origin]+[origin+v for v in range(1,5)],[origin]+[origin+v for v in range(6,10)]]
        ref = rng.normal(size=(6,2048)).astype('f')
        x = rng.normal(size=(4,2048)).astype('f')
        entries = {i:(None,None,x[i]) for i in range(4)}
        with tempfile.TemporaryDirectory() as tmp, patch.object(m,'SIZE',2), patch.object(m,'OUT',Path(tmp)):
            for j,fold in enumerate(halves):
                m.record(Path(tmp)/f'fold{j}'/'direction.json',dict(run='a',fit_ids_sha256=m.objhash([rows[i]['id'] for i in fold]),
                         candidate_sha256=[m.sha_tensor(w) for w in weights[j]]))
            def measured(pipe,gpu,orig,weight,rs,ix,e,folder,run):
                self.assertEqual(ix,halves[1-int(folder.name[-1])])
                return x[ix]+float(weight[0])
            with patch.object(m,'rendered_bank',side_effect=measured):
                _,_,curves,pooled = m.validate_folds(None,None,rows,halves,ref,entries,origin,weights,'a')
            self.assertEqual(len(curves),2)
            for j in range(5):
                pred = x.copy()
                for k,hold in enumerate(halves):
                    pred[hold]+=float(weights[1-k][j][0])
                self.assertAlmostEqual(pooled[j],m.fid_terms(pred,ref)['fid'])
            with self.assertRaisesRegex(ValueError,'also supplied a gradient'):
                m.validate_folds(None,None,rows,[[0,1],[0,2]],ref,entries,origin,weights,'a')


if __name__=='__main__':
    unittest.main()
