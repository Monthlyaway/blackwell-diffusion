"""CPU tests of SANA promotion and a resumed four-arm evaluation using real PNG and FID bookkeeping."""
from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import sana_final5000 as final
import search_gains


class Evaluator:
    def fid_features(self, paths):
        values = np.zeros((len(paths),2048),dtype=np.float32)
        for i,path in enumerate(paths):
            with Image.open(path) as im:
                values[i,:3] = np.asarray(im)[0,0].astype(np.float32)/255.
        return values


class Experiment(search_gains.Experiment):
    def __init__(self,model,output,source):
        self.model,self.output,self.steps,self.resolution=model,output,20,1024
        self.pipe = self
        self.layers = list(range(200))
        self.evaluator,self.feature_policy = Evaluator(),{'mode':'clean'}
        self.gains = final.BASE
        self.offset = {'svd':0,'i3':9,'bf16':12}[output.name]
        final.save(output/'source.json',dict(model=model,source=output.name),immutable=True)

    def set_gains(self,gains):
        self.gains = tuple(gains)


class FinalSana(unittest.TestCase):
    def test_gate_deduplicates_physical_candidates_before_ranking(self):
        def row(gains, fid, seconds=1.):
            return dict(gains=gains,fid=fid,svd_fid=100.,i3_fid=99.,seconds=seconds,svd_seconds=1.)
        estimates = dict(query_FID=row([.9375,1.],98.,1.05),anchored_KID_U=row([1.0625,1.],97.,1.05001),
                         radius_corrected_FID=row([.9375,1.],96.),native=row([1.,.9375],98.),
                         deterministic=row([1.,1.],95.))
        ranking,chosen = final.choose(estimates,final.ORDER,1.05)
        self.assertEqual(len(ranking),4)
        self.assertEqual(chosen['role'],'query_FID')
        self.assertEqual(chosen['roles'],['query_FID','radius_corrected_FID'])
        self.assertEqual(chosen['fid'],98.)
        self.assertFalse(ranking[1]['eligible'])
        self.assertFalse(ranking[-1]['eligible'])
        estimates['native']['fid']=97.9
        self.assertEqual(final.choose(estimates,final.ORDER,1.05)[1]['role'],'native')
        for v in estimates.values():
            v['fid']=99.
        self.assertIsNone(final.choose(estimates,final.ORDER,1.05)[1])
        estimates['native']['fid']=float('nan')
        with self.assertRaises(ValueError):
            final.choose(estimates,final.ORDER,1.05)

    def test_nonadvance_and_resume(self):
        with tempfile.TemporaryDirectory() as name, ExitStack() as stack:
            tmp=Path(name)
            folder=tmp/'study'
            stack.enter_context(patch.object(final,'OUT',folder))
            selection = dict(selected_role=None,gains=None)
            final.save(folder/'protocol.json',{})
            final.save(folder/'selection.json',selection)
            final.run([],{},selection,[])
            self.assertEqual(final.read(folder/'completion.json')['n'],0)
            self.assertFalse((folder/'design.json').exists())
            final.run([],{},selection,[])
            folder=tmp/'promoted'
            final.OUT=folder
            final.save(folder/'protocol.json',{})
            selection=dict(selected_role='query_FID',gains=[.9375,1.])
            final.save(folder/'selection.json',selection)
            fake_rows = []
            refs = tmp/'reference'
            refs.mkdir()
            for i in range(33):
                path=refs/f'{i}.png'
                Image.new('RGB',(4,4),(i,2*i,i)).save(path)
                fake_rows.append(dict(id=str(i),filename=str(i),prompt=str(i),seed=i,reference_image=str(path)))
            rows,timing=fake_rows[:20],fake_rows[20:]
            embeds=tmp/'embeddings'
            embeds.mkdir()
            for row in fake_rows:
                (embeds/(row['id']+'.pt')).write_bytes(b'x')
            spec = dict(steps=20,resolution=1024,real_archive_sha256='archive',feature_policy={'mode':'clean'},groups=10,seed=20261207,panel_sha256='panel')
            interrupted=True
            renders = []
            def generate(pipe,model,row,resolution,steps):
                if len(renders)==5 and interrupted:
                    raise RuntimeError('simulated interruption')
                renders.append((pipe.offset,pipe.gains,row['id']))
                i=int(row['id'])
                return Image.new('RGB',(4,4),(i+pipe.offset,2*i+int(100*pipe.gains[0]),i))
            stack.enter_context(patch.object(final,'Experiment',Experiment))
            stack.enter_context(patch.object(final,'BF16Experiment',lambda output,spec:Experiment('sana',output,None)))
            stack.enter_context(patch.object(final,'complete_references',return_value='archive'))
            stack.enter_context(patch.object(final,'encode_manifest',return_value=embeds))
            stack.enter_context(patch.object(final,'encoder_cache_key',lambda row:row['id']))
            stack.enter_context(patch.object(final,'exclusive'))
            stack.enter_context(patch('pilot_deterministic_down.exclusive'))
            stack.enter_context(patch('torch.cuda.get_device_capability',return_value=(12,0)))
            stack.enter_context(patch('torch.cuda.get_device_name',return_value='mock 5090'))
            stack.enter_context(patch('torch.cuda.synchronize'))
            stack.enter_context(patch('search_gains.generate_one',generate))
            stack.enter_context(patch('pilot_deterministic_down.generate_one',generate))
            with self.assertRaisesRegex(RuntimeError,'simulated interruption'):
                final.run(rows,spec,selection,timing)
            self.assertFalse((folder/'completion.json').exists())
            interrupted=False
            final.run(rows,spec,selection,timing)
            summary=final.read(folder/'confirmation.json')
            self.assertEqual(set(summary['scores']),{'selected','svd','i3','bf16'})
            self.assertEqual(set(summary['paired_selected_minus']),set(final.CONTROLS))
            for ctrl,s in summary['paired_selected_minus'].items():
                self.assertAlmostEqual(s['full']['difference'],summary['scores']['selected']['fid']-summary['scores'][ctrl]['fid'])
                self.assertEqual(len(s['leave_group_out_delta']),10)
            self.assertEqual(final.read(folder/'completion.json')['n'],20)
            self.assertEqual(len([r for r in renders if int(r[2])<20]),80)
            self.assertEqual(len(renders),80+4*13)
            previous=final.digest(folder/'completion.json')
            final.run(rows,spec,selection,timing)
            self.assertEqual(len(renders),80+4*13)
            self.assertEqual(previous,final.digest(folder/'completion.json'))


if __name__=='__main__':
    unittest.main()
