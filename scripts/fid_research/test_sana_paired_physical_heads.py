"""CPU fixtures for prospective panel replay and common-prefix native SANA image accounting."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

import sana_paired_physical_heads as driver
import sana_paired_physical_panel as panel


class Pairing(unittest.TestCase):
    def test_exclude_historical_prompts_names_seeds_and_jpeg_bytes(self):
        meta = {key:dict(category='cat',prompt=key) for key in
                ('old','crc-alias','prompt-alias','manifest-name','seed-adjacent','only-fresh')}
        meta['prompt-alias']['prompt']='OLD!'
        exclude = panel.history.Exclusions()
        exclude.add([dict(id='test',filename='manifest-name',prompt='other',seed=panel.official_seed('seed-adjacent'))])
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            with ZipFile(root/'src.zip','w') as z:
                for key in meta:
                    z.writestr('cat/'+key+'.jpg', ('old' if key=='crc-alias' else key).encode())
            with ZipFile(root/'src.zip') as z:
                rows,_ = panel.reserve(meta,z,exclude,{'old'},1,root,1)
            self.assertEqual([r['filename'] for r in rows],['only-fresh'])

    def test_new_materialized_rows_cannot_change_the_frozen_inventory(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root/'results/sana/new'
            prev = root/'artifacts/calibration/past/owned'
            prev.mkdir(parents=True)
            out.mkdir(parents=True)
            (prev/'old.safetensors').touch()
            meta={'old':{},'extra':{}}
            with patch.object(panel,'ROOT',root),patch.object(panel,'OUT',out):
                _,seen,frozen = panel.snapshot(meta,{},None)
                (prev/'extra.safetensors').touch()
                _,again,replay = panel.snapshot(meta,{},frozen)
            self.assertEqual((seen,again),({'old'},{'old'}))
            self.assertEqual(replay,frozen)

    def test_same_prefix_changes_only_the_terminal_gemm_and_png(self):
        row = dict(id='mjhq:fixture',filename='fixture',seed=1)
        spec = dict(timesteps=list(range(19,-1,-1)),sigmas=list(range(21)))
        synth = torch.Generator().manual_seed(73)
        hidden = torch.randn(2,1024,2240,generator=synth).bfloat16()
        source = torch.nn.Linear(2240,32,dtype=torch.bfloat16)
        weights={a:dict(weight=(source.weight.float()*v).bfloat16(),bias=source.bias) for a,v in zip(driver.ARMS,(1.,.75,1.25))}
        class Solver:
            def __init__(self):
                self.step_index = 0
                self.lower_order_nums = 2
                self.model_outputs = [torch.zeros(1,32,32,32),torch.ones(1,32,32,32)]
                self.sigmas = torch.tensor(spec['sigmas'])
            def step(self,v,t,sample,*args,**kwargs):
                self.step_index += 1
                return (sample+v+self.model_outputs[0]-self.model_outputs[1],)
        pipe = SimpleNamespace(scheduler=Solver(),transformer=SimpleNamespace(proj_out=source,config=SimpleNamespace(patch_size=1)),
                               guidance_scale=4.5)
        def decode(pipe,z):
            colour=tuple(bytes.fromhex(driver.phys.tensor_sha(z))[:3])
            return Image.new('RGB',(1024,1024),color=colour)
        renders=[]
        def ordinary(pipe,m,r,side,steps):
            renders.append(r['id'])
            v=torch.zeros(1,32,32,32)
            sample=torch.zeros_like(v)
            for i,t in enumerate(spec['timesteps']):
                output = pipe.transformer.proj_out(hidden if i==19 else hidden[:,:1])
                if i==19:
                    v=driver.phys.geom.guided_head(output)
                sample,=pipe.scheduler.step(v,torch.tensor(t),sample)
            return decode(pipe,sample)
        def replay(v,state,spec):
            return state['sample']+v+state['history0']-state['history1']
        read_file = driver.load_file
        with TemporaryDirectory() as tmp,ExitStack() as st:
            st.enter_context(patch.object(driver,'OUT',Path(tmp)))
            st.enter_context(patch.object(driver.cap,'DPMSolverMultistepScheduler',Solver))
            st.enter_context(patch.object(driver.phys,'generate_one',side_effect=ordinary))
            st.enter_context(patch.object(driver.phys,'replay',side_effect=replay))
            st.enter_context(patch.object(driver.cap,'decode',side_effect=decode))
            st.enter_context(patch.object(driver,'load_file',side_effect=lambda path,device:read_file(path,device='cpu')))
            driver.capture(pipe,row,spec,'emb','run')
            driver.render_row(pipe,row,spec,weights,'run')
            result=driver.check_render(row,'run')
            self.assertEqual(len(set(result['rgb'].values())),3)
            driver.capture(pipe,row,spec,'emb','run')
            driver.render_row(pipe,row,spec,weights,'run')
            self.assertEqual(renders,['mjhq:fixture'])
            driver.png(row,'anchored').write_bytes(b'changed')
            with self.assertRaises(ValueError):
                driver.check_render(row,'run')

    def test_pair_signs_and_common_deletions_match_row_factor_fid(self):
        rng=np.random.default_rng(87)
        labels=np.repeat(np.arange(10),40)
        banks={a:rng.normal(size=(400,8)) for a in ('reference',*driver.ARMS)}
        stats=driver.statistics(banks,labels)
        p=stats['contrasts']['anchored_minus_matched']
        def delta(idx):
            return driver.phys.gaussian_fid(banks['anchored'][idx],banks['reference'][idx])-driver.phys.gaussian_fid(
                banks['matched'][idx],banks['reference'][idx])
        np.testing.assert_allclose([p['value'],*p['deleted']],[delta(slice(None)),*[delta(labels!=i) for i in range(10)]],atol=1e-7)


if __name__=='__main__':
    unittest.main()
