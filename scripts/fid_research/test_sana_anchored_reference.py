import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import sana_anchored_reference as repair


class AnchoredReferenceTests(unittest.TestCase):
    def test_only_previously_observed_reference_difference(self):
        parent=np.zeros((16,5),dtype=np.float32)
        cold=parent.copy()
        cold[:8,2]=0.0001
        repair.check_discrepancy(cold,cold.copy(),parent)
        other=cold.copy()
        other[7,2]=0.0002
        with self.assertRaises(ValueError):
            repair.check_discrepancy(other,cold,parent)
        other=cold.copy()
        other[8,0]=0.0001
        with self.assertRaises(ValueError):
            repair.check_discrepancy(other,other,parent)

    def test_byte_comparison_rejects_any_changed_arm(self):
        m=np.arange(32,dtype=np.float32).reshape(8,4)
        truth={key:m.copy() for key in repair.ORDER}
        repair.verify_replay(truth,truth)
        for arm in repair.ORDER:
            trial=dict(truth)
            trial[arm]=m.copy()
            trial[arm][0,0]=1e-7
            with self.subTest(arm=arm),self.assertRaisesRegex(ValueError,arm):
                repair.verify_replay(trial,truth)

    def test_extraction_order_and_cpu_replay(self):
        scorer={'batch_size':8}
        ancestry={'scorer':scorer,'implementation':'pinned'}
        rows=[{'id':str(i)} for i in range(8)]
        expected={a:np.full((8,4),i,dtype=np.float32) for i,a in enumerate(repair.ORDER)}
        paths={a:[Path(a)] for a in expected}
        observed=[]
        class Fake:
            def __init__(self,device,batch_size):
                self.settings=(device,batch_size)
            def fid_features(self,ordered):
                a=str(ordered[0])
                observed.append(a)
                return expected[a].copy()
        with TemporaryDirectory() as tmp,patch.object(repair,'OUT',Path(tmp)),patch.object(repair,'ORIGINAL',Path(tmp)),\
             patch.object(repair.original.phys.cap.midpoint,'prepare_device'),patch.object(repair.original.study,'policy',return_value=scorer),\
             patch.object(repair.original.phys,'ImageEvaluator',Fake):
            f=Path(tmp)/'ordinary/features'
            f.mkdir(parents=True)
            for k in ['reference','anchored']:
                (f/(k+'.npz')).write_bytes(k.encode())
            repair.replay(True,rows,ancestry,expected,paths)
            self.assertEqual(observed,list(repair.ORDER))
            repair.replay(False,rows,ancestry,expected,paths)
            self.assertEqual(observed,list(repair.ORDER))
            with self.assertRaises(ValueError):
                repair.replay(False,rows[::-1],ancestry,expected,paths)
            with self.assertRaises(ValueError):
                repair.replay(False,rows,{**ancestry,'implementation':'changed'},expected,paths)


if __name__=='__main__':
    unittest.main()
