"""CPU coverage of the FLUX.1-dev V-only final selection, donor isolation, generation replay and FID interval."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,main
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import flux_dev_v_row_final5000 as study
from search_fid_features import fid_terms


class DevVFinal(TestCase):
    def setUp(self):
        self.ctx=ExitStack()
        self.addCleanup(self.ctx.close)
        self.tmp=Path(self.ctx.enter_context(TemporaryDirectory()))
        self.root=self.tmp/'vfinal'
        self.root.mkdir()
        self.ctx.enter_context(patch.object(study,'OUT',self.root))
        self.physical=dict(unit='u',plus='p',minus='m')
        self.rows=[dict(id=f'id{i}',filename=f'test-{i}',seed=i) for i in range(3)]

    def decision(self,winner):
        scores={k:dict(fid=2 if k!=winner else 1) for k in study.parent.ROLES}
        selection=dict(scores=scores,winner=winner,n=128,physical=self.physical)
        if winner=='unit':
            return selection,None,dict(status='closed_unit',selected='unit',advance=False,n=0)
        report=dict(physical={a:self.physical[a] for a in ('unit',winner)},n=256,advance=True,selected=winner,
                    scores={'unit':dict(fid=50),winner:dict(fid=49)},median_seconds={'unit':1.,winner:1.05})
        return selection,report,dict(status='measured',advance=True,n=256,selected=winner)

    def test_gate_both_directions_and_strict_thresholds(self):
        s,r,d=self.decision('unit')
        self.assertFalse(study.gate_values(s,r,d,self.physical))
        for a in ('plus','minus'):
            s,r,d=self.decision(a)
            self.assertTrue(study.gate_values(s,r,d,self.physical))
            for scores,sec in [([50,50],[1,1]),([51,50],[1,1.05000001])]:
                r.update(scores={'unit':dict(fid=scores[0]),a:dict(fid=scores[1])},median_seconds={'unit':sec[0],a:sec[1]},advance=False)
                d['advance']=False
                self.assertFalse(study.gate_values(s,r,d,self.physical))
            r['physical'][a]='different'
            with self.assertRaises(ValueError):
                study.gate_values(s,r,d,self.physical)

    def test_closed_writes_zero_work_and_never_queries_common(self):
        for k in ('protocol','implementation','selection'):
            study.save(self.root/(k+'.json'),{},immutable=True)
        with patch.object(study,'register',return_value=({},[],[])),patch.object(study,'bind',return_value=({},{})),                 patch.object(study,'freeze',return_value=dict(advance=False,selected='unit')),                 patch.object(study,'donor_banks',side_effect=AssertionError('terminal data accessed')):
            done=study.execute('gate')
            self.assertEqual((done['n'],done['new_quality_images'],done['reused_quality_images'],done['new_timing_calls']),(0,0,0,0))
            self.assertEqual(study.execute('verify'),done)
            (self.root/'ordinary').mkdir()
            with self.assertRaises(ValueError):
                study.execute('verify')

    def test_advanced_gate_does_not_need_donor_until_evaluation(self):
        for k in ('protocol','selection','implementation'):
            study.save(self.root/(k+'.json'),{})
        with patch.object(study,'register',return_value=({},[],[])),patch.object(study,'bind',return_value=({},{})),                 patch.object(study,'freeze',return_value=dict(advance=True,selected='minus')),patch.object(study.donor,'OUT',self.tmp/'missing'):
            self.assertTrue(study.execute('gate')['advance'])
            with self.assertRaises(FileNotFoundError):
                study.execute('run')
            self.assertFalse((self.root/'completion.json').is_file())
            self.assertFalse((self.root/'ordinary').exists())

    def test_incomplete_final_cannot_be_read_in_verification(self):
        with patch.object(study,'register',side_effect=AssertionError('Read incomplete final')):
            with self.assertRaises(FileNotFoundError):
                study.execute('verify')

    def test_donor_rejects_official_alias_and_order_mismatch(self):
        root=self.tmp/'donor'
        root.mkdir()
        (root/'completion.json').write_text('{}')
        spec=dict(steps=50,manifest={'sha256':'m'},ordered_ids_sha256='order',checkpoint_sha256='checkpoint')
        receipt=dict(source_study='donor',model='flux_dev',n=5000,status='measured',protocol_sha256=study.donor.PLAN,
                     steps=50,resolution=1024,common_manifest_sha256='m',ordered_ids_sha256='order',
                     roles={'official':dict(gains=[1.,.96875])})
        rows=[{'id':str(i)} for i in range(5000)]
        study.save(self.tmp/'source/design.json',{})
        with patch.object(study,'ROOT',self.tmp),patch.object(study.donor,'OUT',root),patch.object(study.parent,'SOURCE',self.tmp/'source'), \
                patch.object(study.donor,'verify',return_value=receipt):
            with self.assertRaisesRegex(ValueError,'official deployment'):
                study.donor_banks(rows,spec,{})
            receipt['ordered_ids_sha256']='different'
            with self.assertRaisesRegex(ValueError,'common panel'):
                study.donor_banks(rows,spec,{})

    def test_only_selected_images_generated_and_missing_or_changed_payload_is_rejected(self):
        class Backend:
            def __init__(self):
                self.evaluator=self
                self.names=[]
            def activate(self,name):
                self.names.append(name)
            def image(self,name,row):
                return Image.new('RGB',(1024,1024),color=(row['seed'],15,33))
            def fid_features(self,paths):
                return np.ones((len(paths),2048),dtype=np.float32)
        dep=Backend(); live=study.Selected(dep,'minus')
        with patch.object(study.donor,'source',side_effect=lambda p:dict(path=str(p),sha256=study.digest(p))):
            bank,proof=study.fresh(self.rows,'run',{'mode':'fixture'},live)
            self.assertEqual(dep.names,['minus']*3)
            saved,meta=study.fresh(self.rows,'run',{'mode':'fixture'},None)
            np.testing.assert_array_equal(saved,bank)
            self.assertEqual(meta,proof)
            self.assertFalse((self.root/'ordinary/features/reference.npz').exists())
            self.assertFalse((self.root/'ordinary/images/unit').exists())
            (self.root/'ordinary/images/selected/test-1.png').write_bytes(b'bad')
            with self.assertRaises(ValueError):
                study.fresh(self.rows,'run',{'mode':'fixture'},None)

    def test_same_feature_rows_and_deleted_references_define_the_contrast(self):
        rng=np.random.default_rng(591)
        ids=np.arange(50)%10
        a,b,r=(rng.normal(size=(50,4)).astype(np.float32) for _ in range(3))
        out=study.estimates(a,b,r,ids)
        c=out['contrasts']['selected_minus_unit']
        self.assertAlmostEqual(c['delta'],fid_terms(b,r)['fid']-fid_terms(a,r)['fid'],places=10)
        for i,delta in enumerate(c['delete_group_deltas']):
            kept=ids!=i
            self.assertAlmostEqual(delta,fid_terms(b[kept],r[kept])['fid']-fid_terms(a[kept],r[kept])['fid'],places=10)
        self.assertLess(c['approximate_t95'][0],c['delta'])
        self.assertGreater(c['approximate_t95'][1],c['delta'])
        with self.assertRaises(ValueError):
            study.estimates(a,b[:-1],r,ids)


if __name__=='__main__':
    torch.set_num_threads(2)
    main()
