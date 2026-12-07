"""CPU tests for conditional PixArt time-contrast confirmation."""
from contextlib import ExitStack
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

import pixart_time_contrast_confirm as study

panel, fit = study.panel, study.fit


class TimeConfirm(unittest.TestCase):
    def setUp(self):
        self.canonical = dict(gain=[fit.K0,fit.V0],weights_sha256=dict(full_0='static-hash',svd32='base-hash'))
        self.plan = dict(manifest_sha256='fresh',design_sha256=panel.DESIGN,ordered_reference_sha256='refs',scorer={'test':True})

    def selection(self,u):
        p = dict(static=dict.fromkeys(fit.PERIODS,'static-hash'),svd32=dict.fromkeys(fit.PERIODS,'base-hash'))
        p['candidate'] = dict(first4='early',last16='late') if u else p['static'].copy()
        points = dict(candidate=fit.phase_points(u),static=fit.phase_points(0.),svd32=dict.fromkeys(fit.PERIODS,[0.,0.]))
        return dict(confirmation_manifest=dict(path=str(panel.MANIFEST.relative_to(study.ROOT)),sha256='fresh'),design=panel.DESIGN,
                    status='selected',n=100,physical=p,points=points,schedule_sha256={a:study.objhash([b['first4']]*4+[b['last16']]*16)
                    for a,b in p.items()},u=u,winner='plus' if u else 'static',advance=bool(u),
                    scores=dict(static=dict(fid=3.),plus=dict(fid=2.)),implementation='fit-hash')

    def test_registered_data_disjoint_and_archive_reproduces_locked_cohort(self):
        plan,rows = panel.register()
        self.assertEqual(len(rows),400)
        with ZipFile(panel.ARCHIVE) as archive:
            excluded = [r for p in plan['prior_manifests'] for r in panel.read(panel.ROOT/p)]
            rebuilt,counts=panel.sample(panel.read(panel.METADATA),archive,excluded,panel.read(panel.CACHE_LOCK))
            self.assertEqual(rows,rebuilt)
            self.assertEqual(counts,plan['excluded_counts'])
        self.assertFalse({r['id'] for r in rows}&{r['id'] for r in excluded})
        self.assertFalse({panel.lexical(r['prompt']) for r in rows}&{panel.lexical(r['prompt']) for r in excluded})
        self.assertEqual(set(study.groups(rows)),set(range(10)))

    def test_real_jpeg_tamper_detected(self):
        with TemporaryDirectory() as td, patch.object(panel,'DATA',Path(td)), BytesIO() as b:
            row=dict(filename='one',category='art',reference_image=str(Path(td)/'mjhq_images/art/one.jpg'))
            with ZipFile(b,'w') as z:
                z.writestr('art/one.jpg',b'pinned original')
            with ZipFile(b) as z:
                self.assertEqual(len(panel.reference_hashes(z,[row],True)),1)
                Path(row['reference_image']).write_bytes(b'substituted')
                with self.assertRaisesRegex(ValueError,'bytes changed'):
                    panel.reference_hashes(z,[row],False)

    def test_source_phase_alias_and_false_fit_improvement_rejected(self):
        current=self.selection(.125)
        self.assertTrue(study.authenticate_selection(current,self.canonical,self.plan))
        for mutate in (lambda v:v['physical']['candidate'].update(last16='static-hash'),
                       lambda v:v['physical']['static'].update(first4='other',last16='other'),
                       lambda v:v['scores']['plus'].update(fid=3.),
                       lambda v:v['confirmation_manifest'].update(sha256='other'),
                       lambda v:v['points']['candidate'].update(last16=[0,0])):
            bad=deepcopy(current)
            mutate(bad)
            bad['schedule_sha256']={k:study.objhash([q['first4']]*4+[q['last16']]*16) for k,q in bad['physical'].items()}
            with self.assertRaises(ValueError):
                study.authenticate_selection(bad,self.canonical,self.plan)

    def test_strict_fid_and_inclusive_median_gate_against_both_controls(self):
        scores={a:dict(fid=x) for a,x in zip(study.ARMS,(10.,11.,12.))}
        times=dict(candidate=1.05,static=1.,svd32=1.)
        self.assertTrue(study.gate(scores,times)['advance'])
        for a in ('static','svd32'):
            with self.subTest(control=a):
                self.assertFalse(study.gate({**scores,a:dict(fid=10.)},times)['advance'])
                self.assertFalse(study.gate(scores,{**times,a:.99999})['advance'])
        with self.assertRaises(ValueError):
            study.gate(scores,{**times,'candidate':np.nan})

    def setup_execution(self,stack,root,rows,selection):
        stack.enter_context(patch.object(study,'OUT',root))
        stack.enter_context(patch.object(study,'register',return_value=(self.plan,rows,'confirm-impl')))
        stack.enter_context(patch.object(fit,'verify_fit',return_value=selection))
        (root/'confirm_implementation.json').write_text('{}')
        (root/'implementation.json').write_text('fixed fit')
        selection['implementation']=study.digest(root/'implementation.json')
        (root/'fit').mkdir()
        study.record(root/'fit/selection.json',selection)
        p='results/pixart/trajectory_gain_final5000_v1/selection.json'
        # Use actual, independently frozen baseline certificate for this mocked fit result.
        original=panel.read(study.ROOT/p)
        for a,key in [('svd32','svd32'),('static','full_0'),('candidate','full_0')]:
            if a!='candidate' or not selection['advance']:
                selection['physical'][a]=dict.fromkeys(fit.PERIODS,original['weights_sha256'][key])
        selection['schedule_sha256']={a:study.objhash([v['first4']]*4+[v['last16']]*16) for a,v in selection['physical'].items()}
        study.record(root/'fit/selection.json',selection)
        study.record(root/'design.json',{'sources':{p:study.digest(study.ROOT/p)}})

    def test_zero_fit_writes_only_closure_and_cpu_verifies(self):
        with TemporaryDirectory() as td, ExitStack() as stack:
            root=Path(td)
            self.setup_execution(stack,root,[],self.selection(0.))
            for api,obj in ((fit,'deployment'),(fit.parent,'runtime'),(fit.parent,'embeddings'),
                            (study,'embedding_receipt'),(study.grid,'measure'),(study.grid,'benchmark')):
                stack.enter_context(patch.object(api,obj,side_effect=AssertionError('Zero control allocated inference or features')))
            receipt=study.execute(replay=False)
            self.assertEqual(receipt['new_confirmation_images'],0)
            self.assertEqual(receipt,study.verify_confirm())
            self.assertEqual([p.name for p in (root/'confirm').iterdir()],['completion.json'])
            (root/'confirm/images').mkdir()
            with self.assertRaisesRegex(ValueError,'Unexpected image'):
                study.verify_confirm()

    def test_measured_branch_resumes_and_checks_raw_timing(self):
        rows=[dict(id=f'id-{i}',category=str(i%10),seed=i,filename=f'{i:04d}') for i in range(400)]
        with TemporaryDirectory() as td, ExitStack() as stack:
            root=Path(td)
            self.setup_execution(stack,root,rows,self.selection(.125))
            stack.enter_context(patch.object(fit.parent,'runtime'))
            stack.enter_context(patch.object(fit.parent,'embeddings',return_value='emb'))
            stack.enter_context(patch.object(study,'embedding_receipt',return_value='emb'))
            engine=object()
            stack.enter_context(patch.object(fit,'deployment',return_value=engine))
            seconds=dict(candidate=1.05,static=1.,svd32=1.)
            def measure(folder,ordered,arms,run,scorer,deploy):
                self.assertEqual(ordered,rows)
                self.assertEqual(arms,list(study.ARMS))
                self.assertEqual(scorer,self.plan['scorer'])
                if deploy is not None and not (folder/'latency.json').exists():
                    raw={a:[dict(id=r['id'],seed=r['seed'],seconds=sec) for r in rows[3:13]] for a,sec in seconds.items()}
                    study.record(folder/'latency.json',dict(run=run,warmup=3,timed=10,order=study.grid.timing_order(rows,arms),
                                                          samples=raw,median_seconds=seconds))
                    raise InterruptedError('Partial after execution identity')
                return {a:a for a in ['reference',*arms]},dict(run=run,n=400,scores={a:dict(fid=i+10.) for i,a in enumerate(arms)})
            stack.enter_context(patch.object(study.grid,'measure',side_effect=measure))
            stack.enter_context(patch.object(study,'paired_estimates',return_value={'test':True}))
            with self.assertRaises(InterruptedError):
                study.execute(replay=False)
            self.assertFalse((root/'confirm/completion.json').exists())
            done=study.execute(replay=False)
            self.assertEqual(done['new_confirmation_images'],1200)
            self.assertTrue(done['advance'])
            self.assertEqual(done,study.verify_confirm())
            path=root/'confirm/latency.json'
            raw=panel.read(path)
            raw['samples']['static'][0]['seed']+=999
            study.record(path,raw)
            with self.assertRaisesRegex(ValueError,'timing prompts'):
                study.verify_confirm()

    def test_frozen_png_receipt_is_checked_and_valid_row_reuses_image(self):
        with TemporaryDirectory() as td:
            folder=Path(td)
            row=dict(id='test',seed=12,filename='one')
            class Engine:
                def activate(self,arm):
                    self.current=arm
                def image(self,arm,row):
                    assert self.current==arm
                    return Image.new('RGB',(1024,1024),'white')
            first=study.grid.row_images(folder,row,['a','b'],'run',Engine())
            self.assertEqual(first,study.grid.row_images(folder,row,['a','b'],'run'))
            (folder/'images/a/one.png').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'image or receipt changed'):
                study.grid.row_images(folder,row,['a','b'],'run')
            with self.assertRaisesRegex(ValueError,'another run'):
                study.grid.row_images(folder,row,['a','b'],'altered')


if __name__=='__main__':
    unittest.main()
