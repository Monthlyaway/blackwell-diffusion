"""CPU contracts for the actual BF16 head/scheduler replay, aliases and recoverable physical row state."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import sana_head_step_driver as d


def make_pipe():
    head = torch.nn.Linear(2240,32,dtype=torch.bfloat16)
    head.load_state_dict(d.endpoints()[0])
    scheduler = deepcopy(d.cap._solver(torch.device('cpu')))
    return SimpleNamespace(scheduler=scheduler,transformer=SimpleNamespace(proj_out=head,config=SimpleNamespace(patch_size=1)),
                           guidance_scale=4.5)


def decode_image(pipe,z):
    # Deterministic 1024px carrier for this CPU test. Production uses the pinned BF16 DC-AE.
    data = (z[0,:3].float().squeeze().clamp(-1,1)*100+128).byte().permute(1,2,0).contiguous().numpy()
    return Image.fromarray(data).resize((1024,1024),Image.Resampling.NEAREST)


def fake_generation(pipe,model,row,size,steps):
    solver = pipe.scheduler
    solver.set_timesteps(steps,device='cpu')
    g = torch.Generator().manual_seed(row['seed'])
    sample = torch.randn(1,32,32,32,generator=g)
    hidden = torch.randn(2,2240,1024,generator=g,dtype=torch.bfloat16).transpose(1,2)
    for i,t in enumerate(solver.timesteps):
        end = i==19
        y=pipe.transformer.proj_out(hidden if end else hidden[:,0:1,:])
        v=d.phys.geom.guided_head(y) if end else torch.zeros_like(sample)
        sample=solver.step(v,t,sample,return_dict=False)[0]
    return decode_image(pipe,sample)


class PhysicalStep(TestCase):
    def test_exact_native_shape_and_stock_replay_includes_stride(self):
        with patch.object(d,'generate_one',side_effect=fake_generation), patch.object(d.cap,'decode',side_effect=decode_image):
            s,im,rec=d.observe(make_pipe(),dict(seed=7),d.read(d.SPEC))
        self.assertEqual(rec['calls'],20)
        self.assertEqual(im.size,(1024,1024))
        self.assertNotEqual(rec['stride'],list(s['hidden'].stride()))
        self.assertEqual(set(s),{'history0','history1','sample','hidden'})
        self.assertEqual(d.cap.rgb_hash(im),rec['rgb'])

    def test_atomic_restart_and_stale_shared_prefix_rejected(self):
        row=dict(filename='f',id='r',seed=81)
        with TemporaryDirectory(dir=d.ROOT) as tmp, patch.object(d,'LOCAL',Path(tmp)), patch.object(
                d,'generate_one',side_effect=fake_generation) as gen, patch.object(d.cap,'decode',side_effect=decode_image):
            pipe=make_pipe()
            heads={k:d.head_weights(a) for k,a in d.BASE.items()}
            spec=d.read(d.SPEC)
            args=(pipe,row,spec,'fit/base',heads,{'protocol':'test','implementation':'test'},'emb')
            rec=d.render_row(*args)
            self.assertEqual(set(rec['images']),set(d.BASE))
            self.assertEqual(gen.call_count,1)
            self.assertEqual(d.render_row(*args),rec)
            self.assertEqual(gen.call_count,1)
            path=d.state_file(row)
            with path.open('ab') as stream:
                stream.write(b'wrong')
            with self.assertRaisesRegex(ValueError,'shared fit trajectory'):
                d.render_row(*args)

    def test_conditional_arms_are_unique_physical_bytes(self):
        self.assertEqual([d.physical_alias(a) for a in (0.,.5,1.,.25)],['stock','half','full','probe'])
        for arm,expected in [('stock',{}),('full',{'stock':0.,'full':1.}),('half',{'stock':0.,'full':1.,'selected':.5})]:
            a = d.BASE[arm]
            with patch.object(d,'selected',return_value=dict(winner=arm,alpha=a,head_words=d.word_ids(d.head_weights(a)))):
                self.assertEqual(d.confirmation_arms({}),expected)

    def test_native_clock_orders_rotate_over_all_arms(self):
        for names in (['stock','full'],['stock','full','selected']):
            orders=[d.time_order(names,i) for i in range(13)]
            self.assertTrue(all(set(row)==set(names) for row in orders))
            for arm in names:
                counts=np.bincount([row.index(arm) for row in orders[3:]],minlength=len(names))
                self.assertLessEqual(counts.max()-counts.min(),1)


if __name__=='__main__':
    main()
