"""Independent CPU fixtures for floor gate, physical export, common-donor isolation and terminal replay."""
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,main
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import flux_dev_floor_final5000 as study
from test_flux_dev_v_row_fid import Evaluator


class Terminal(TestCase):
    def setUp(self):
        self.ctx=ExitStack()
        self.addCleanup(self.ctx.close)
        self.root=Path(self.ctx.enter_context(TemporaryDirectory(dir=study.ROOT)))
        self.out=self.root/'final'
        self.ctx.enter_context(patch.object(study,'OUT',self.out))
        self.physical={a:study.parent.objhash(a) for a in study.parent.ARMS}
        self.rows=[dict(id=f'r{i}',filename=f'r{i}',category='fixture',seed=i) for i in range(20)]
        self.timed=[dict(id=f't{i}',filename=f't{i}',category='fixture',seed=i+20) for i in range(13)]
        for name in ('protocol','implementation','selection'):
            study.parent.common.save(self.out/(name+'.json'),{})

    def test_physical_export_contains_only_active_vector_and_rejects_changed_source(self):
        x=torch.tensor([.0078125,.02],dtype=torch.bfloat16)
        z=study.export('p7',x,False)
        self.assertEqual(z['packed_sha256'],study.parent.tensor_digest(x))
        self.assertEqual(study.export('p7',x,True),z)
        p=study.ROOT/z['file']['path']
        study.save_file({study.parent.TARGET:x+1},str(p))
        with self.assertRaisesRegex(ValueError,'Changed exported'):
            study.export('p7',x,True)

    def test_exact_gate_checked_independently_on_frozen_scores(self):
        for winner in study.parent.ARMS:
            fit=dict(n=128,physical=self.physical,scores={a:{'fid':float(a!=winner)} for a in study.parent.ARMS},winner=winner,cost=dict(committed_quality_images=256))
            done=dict(fit_reused_quality_images=128,fit_new_quality_images=256,selected=winner)
            if winner=='unit':
                done.update(status='closed_unit',n=0,advance=False,new_quality_images=0,new_timing_calls=0)
                self.assertFalse(study.gate_values(fit,None,done,self.physical))
                continue
            for fid,s,advance in [(4.,1.05,True),(5.,1.05,False),(4.,1.050001,False)]:
                confirm=dict(n=256,physical=self.physical,selected=winner,fresh_roles=['unit',winner],same_generation_session_as_unit=True,
                             scores={'unit':{'fid':5.},winner:{'fid':fid}},median_seconds={'unit':1.,winner:s},advance=advance)
                done.update(status='measured',n=256,advance=advance,new_quality_images=512,new_timing_calls=26)
                self.assertEqual(study.gate_values(fit,confirm,done,self.physical),advance)
                with self.assertRaisesRegex(ValueError,'gate differs'):
                    study.gate_values(fit,dict(confirm,same_generation_session_as_unit=False),done,self.physical)

    def test_closed_gate_never_reads_common_and_missing_donor_never_regenerates(self):
        path=self.out/'completion.json'
        with patch.object(study,'register',return_value=({},self.rows,self.timed)),patch.object(study,'bind',return_value={}),\
             patch.object(study,'freeze',return_value=dict(advance=False,selected='p13')),\
             patch.object(study.shared,'donor_banks',side_effect=AssertionError('premature donor access')):
            done=study.execute('gate')
            self.assertEqual((done['n'],done['new_quality_images'],done['reused_quality_images'],done['new_timing_calls']),(0,0,0,0))
            self.assertEqual(done,study.execute('verify'))
        path.unlink()
        with patch.object(study,'register',return_value=({},self.rows,self.timed)),patch.object(study,'bind',return_value={}),\
             patch.object(study,'freeze',return_value=dict(advance=True,selected='p13')),patch.object(study.donor,'OUT',self.root/'missing'):
            self.assertTrue(study.execute('gate')['advance'])
            with self.assertRaisesRegex(FileNotFoundError,'Awaiting'):
                study.execute('run')
            with self.assertRaisesRegex(FileNotFoundError,'No complete'):
                study.execute('verify')
        self.assertFalse((self.out/'ordinary').exists())

    def test_fresh_selected_once_resume_and_official_retimed(self):
        rows,timed=self.rows,self.timed
        mat=np.zeros((len(rows),2048),dtype=np.float32)
        mat[:,0]=[r['seed'] for r in rows]
        decision=dict(selected='p13',advance=True,floor=2.**-13,fixed_transformer_sha256='f'*64,
                      selected_export=dict(file={'sha256':'packed'}),physical={k:self.physical[a] for k,a in [('unit','unit'),('selected','p13')]})
        spec=dict(reference_archive_sha256='zip',reference_images_sha256='jpeg',scorer=dict(blas_thread_environment={}),
                  common_dev_implementation_sha256='common',cohorts={},manifest=dict(sha256='panel'),encoder_sha256='encoder',
                  checkpoint_sha256='checkpoint',generation_tf32={},ordered_rows_sha256='ordered',timing_rows_sha256='timed',group_sha256='groups')
        route=dict(fresh=['selected'],reused=['unit'],unit_physical=decision['physical']['unit'],checkpoint_sha256='checkpoint',
                   reference_images_sha256='jpeg',official_fid=0.,unit=dict(sha256='unitbank'),reference=dict(sha256='realbank'))
        for r in rows+timed:
            (self.root/(r['filename']+'.pt')).write_bytes(r['id'].encode())
        files=self.root/'parent'
        study.parent.common.save(files/'protocol.json',{})
        calls=Counter()
        failed=[rows[5]['id']]
        class Model:
            fixed='f'*64
            evaluator=Evaluator()
            def activate(self,k):
                self.k=k
            def image(self,k,r):
                assert self.k==k
                if failed==[r['id']]:
                    raise RuntimeError('interrupt fixture')
                calls[k,r['id']]+=1
                return Image.new('RGB',(1024,1024),(r['seed']+int(k=='p13'),0,0))
            def restore_and_check(self):
                self.k='unit'
        mod=Model()
        estimate=study.shared.estimates
        def narrow(a,b,r,g):
            return estimate(a[:,:1],b[:,:1],r[:,:1],g)
        def patcher(obj,k,v):
            self.ctx.enter_context(patch.object(obj,k,v))
        for obj,k,v in [
            (study,'register',lambda *args:(spec,rows,timed)),(study,'bind',lambda *args:{}),(study,'freeze',lambda *args:decision),
            (study.shared,'donor_banks',lambda *args:(mat,mat.copy(),route)),(study.shared,'estimates',narrow),
            (study.parent,'OUT',files),(study.parent,'Deployment',lambda *args:mod),(study.parent.common,'complete_references',lambda _:'zip'),
            (study.parent.common,'exclusive',lambda:None),(study.parent.flux_dev,'encode_rows',lambda _:None),
            (study.parent.flux_dev,'read_embeddings',lambda *args:None),(study.parent.flux_dev,'embedding_path',lambda r:self.root/(r['filename']+'.pt')),
            (torch.cuda,'get_device_capability',lambda:(12,0)),(torch.cuda,'get_device_name',lambda:'fixture RTX 5090'),(torch.cuda,'synchronize',lambda:None)]:
            patcher(obj,k,v)
        with self.assertRaisesRegex(RuntimeError,'interrupt'):
            study.execute('run')
        self.assertEqual(mod.k,'unit')
        self.assertFalse((self.out/'completion.json').exists())
        failed.clear()
        done=study.execute('run')
        counts=calls.copy()
        self.assertEqual((done['new_quality_images'],done['reused_quality_images'],done['new_timing_calls']),(20,20,26))
        self.assertEqual(sum(counts.values()),46)
        self.assertTrue(all(counts['p13',r['id']]==1 and counts['unit',r['id']]==0 for r in rows))
        self.assertTrue(all(counts[a,r['id']]==1 for r in timed for a in ('unit','p13')))
        self.assertFalse((self.out/'ordinary/images/unit').exists())
        self.assertEqual(done,study.execute('verify'))
        self.assertEqual(counts,calls)
        report=study.read(self.out/'confirmation.json')
        self.assertEqual(len(report['work']['unresolved_attempts']),1)
        self.assertAlmostEqual(report['contrasts']['selected_minus_unit']['delta'],1.,places=7)
        self.assertEqual(len(report['contrasts']['selected_minus_unit']['delete_group_deltas']),10)
        route['reference_images_sha256']='different'
        with self.assertRaisesRegex(ValueError,'canonical'):
            study.execute('verify')
        route['reference_images_sha256']='jpeg'
        (self.out/'ordinary/images/selected/r0.png').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'archived ordinary'):
            study.execute('verify')


if __name__=='__main__':
    torch.set_num_threads(2)
    main()
