"""CPU regression fixtures for the four-call FLUX prefix FID optimizer and audited resumption."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,main
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import flux_terminal_fit as fit
from flux_terminal_confirm import selected_point


class Model:
    def __init__(self,tie=False):
        self.ready=set()
        self.tie=tie
        self.failed=False
        self.fail=False
        self.calls=[]
    def prepare(self,points):
        self.ready.update(points)
    def fingerprint(self,point):
        assert tuple(point) in self.ready
        return hashlib.sha256(fit.label(point).encode()).hexdigest()
    def capture(self,row):
        self.calls.append('capture')
        cap=dict(id=row['id'],seed=row['seed'],source=torch.tensor(row['seed']))
        return cap,Image.new('RGB',(1024,1024),(100+row['seed'],0,0))
    def replay(self,row,capture,point,recorded=False):
        assert capture['seed']==row['seed'] and capture['id']==row['id']
        if self.fail and tuple(point)!=fit.BASE and not self.failed:
            self.failed=True
            raise RuntimeError('simulated interruption')
        self.calls.append('recorded' if recorded else 'unit' if point==fit.BASE else 'probe')
        if recorded:
            value=100
        elif tuple(point)==fit.BASE:
            value=105
        else:
            value=100 if self.tie else int(100+(point[0]-1.)*64)
        return Image.new('RGB',(1024,1024),(value+row['seed'],0,0))


class Evaluator:
    def fid_features(self,imgs):
        xs=[]
        for p in imgs:
            with Image.open(p) as im:
                xs.append(im.getpixel((0,0))[0])
        x=np.zeros((len(xs),2048),dtype=np.float32)
        x[:,0]=xs
        return x


class FLUXFitTests(TestCase):
    def args(self,path):
        fit.save(path/'implementation.json',{})
        rows=[dict(id=f'r{i}',filename=f'f{i}',prompt=f'caption {i}',seed=i) for i in range(4)]
        real=np.zeros((len(rows),2048),dtype=np.float32)
        real[:,0]=np.asarray([94+i for i in range(len(rows))])
        return rows,real,dict(feature_policy=dict(mode='clean'),protocol_sha256='protocol',manifest_sha256='manifest',
                               ordered_rows_sha256=fit.row_hash(rows),reference_sha256='reference')
    def test_fit_realized_minimum_accounting_repeat_and_confirm_interface(self):
        with TemporaryDirectory() as tmp,patch.object(fit,'OUT',Path(tmp)):
            args=self.args(Path(tmp)); model=Model()
            result=fit.optimize_fit(*args,model,Evaluator(),'run')
            self.assertEqual(result['selected'],[.90625,1.])
            self.assertEqual(result['fid'][fit.label(fit.BASE)],36.)
            self.assertEqual(result['repeat']['unit_repeat_fid'],121.)
            self.assertEqual(result['repeat']['bit_exact_rgb_rows'],0)
            self.assertEqual(result['repeat']['recorded_rgb_exact_rows'],4)
            self.assertEqual(result['repeat']['paired_feature_l2_median'],5.)
            n=len(args[0]); point_count=len(result['fid'])
            self.assertEqual(result['cost']['fresh_whole_trajectories'],n)
            self.assertEqual(result['cost']['additional_denoiser_calls'],point_count*n)
            self.assertEqual(result['cost']['vae_decodes'],(point_count+2)*n)
            self.assertEqual(result['cost']['search_objective_images'],point_count*n)
            self.assertEqual(result['cost']['unresolved_attempts'],[])
            bind=dict(protocol_sha256='protocol',fit_implementation_sha256=fit.digest(Path(tmp)/'implementation.json'))
            sel=selected_point(result,{'manifest_sha256':{'search':'manifest'}},bind)
            self.assertTrue(sel is not None)
            fit.optimize_fit(*args,None,None,'run',True)
            path=Path(tmp)/'captures/f0/unit_suffix.png'
            path.write_bytes(b'broken')
            with self.assertRaisesRegex(ValueError,'Original capture'):
                fit.optimize_fit(*args,None,None,'run',True)
    def test_ties_preserve_both_incumbents_and_use_ordinary_center(self):
        with TemporaryDirectory() as tmp,patch.object(fit,'OUT',Path(tmp)):
            args=self.args(Path(tmp))
            result=fit.optimize_fit(*args,Model(tie=True),Evaluator(),'run')
            self.assertEqual(result['selected'],[1.,1.])
            self.assertEqual([r['selected'] for r in result['source_trace']],[[1.,1.]]*2)
            self.assertEqual(len(set(result['fid'].values())),1)
            self.assertNotEqual(result['repeat']['unit_repeat_fid'],result['fid'][fit.label(fit.BASE)])
    def test_resume_after_interruption_retains_audited_original_and_reports_unresolved_work(self):
        with TemporaryDirectory() as tmp,patch.object(fit,'OUT',Path(tmp)):
            args=self.args(Path(tmp)); model=Model();model.fail=True
            with self.assertRaisesRegex(RuntimeError,'interruption'):
                fit.optimize_fit(*args,model,Evaluator(),'run')
            count=model.calls.count('capture'); old=fit.digest(Path(tmp)/'captures/f1/row.json')
            done=fit.optimize_fit(*args,model,Evaluator(),'run')
            self.assertEqual(model.calls.count('capture'),count)
            self.assertEqual(fit.digest(Path(tmp)/'captures/f1/row.json'),old)
            self.assertEqual(len(done['cost']['unresolved_attempts']),1)
            receipt=Path(tmp)/done['cost']['unresolved_attempts'][0]
            self.assertEqual(fit.read(receipt)['kind'],'probe')
            fit.optimize_fit(*args,None,None,'run',True)
    def test_failed_recorded_noise_check_never_accepts_prefix(self):
        with TemporaryDirectory() as tmp,patch.object(fit,'OUT',Path(tmp)):
            rows,_,_=self.args(Path(tmp))
            m=Model()
            real=m.replay
            def corrupt(row,capture,point,recorded=False):
                if recorded: return Image.new('RGB',(1024,1024),'white')
                return real(row,capture,point,recorded)
            with patch.object(m,'replay',side_effect=corrupt), self.assertRaisesRegex(ValueError,'recorded|Recorded'):
                fit.capture_rows(rows,m,'run','hash',lambda:None)
            self.assertFalse((Path(tmp)/'captures/f0/row.json').exists())


if __name__=='__main__':
    main()
