from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import flux_schnell_context_native as native


class NativeT5Gain(unittest.TestCase):
    def test_all_token_fp64_prediction_switches_with_same_cache_used_for_image(self):
        row = dict(id='example',seed=65)
        # A large first token and 255 small tokens expose first-token/weighted-pooling errors.
        t5 = torch.zeros(1,256,5,dtype=torch.bfloat16)
        t5[0,:,0] = -1.
        t5[0,0,0] = 217.
        clip = torch.full((1,3),float(1e3),dtype=torch.bfloat16)
        tensors = dict(prompt_embeds=t5,pooled_prompt_embeds=clip)
        events = []
        def read(model,r,encoder):
            self.assertEqual((model, r, encoder),('schnell',row,'encoder'))
            events.append('read')
            return tensors
        class Pipe:
            num_timesteps = 4
            def __call__(self,**kwargs):
                self.kwargs = kwargs
                return SimpleNamespace(images=[Image.new('RGB',(1024,1024))])
        live = native.Deployment.__new__(native.Deployment)
        live.pipe = Pipe()
        live.encoder = 'encoder'
        live.model = dict(weights=np.array([1.,0.,0.,0.,0.]),intercept=0.)
        live.gains = SimpleNamespace(install=lambda high: events.append(('install',high)))
        live.trace = []
        live.capture_condition = False
        with patch.object(native.fit,'read_text',side_effect=read), patch.object(torch.Tensor,'to',lambda self,device:self):
            live.activate('unit')
            live.image('unit',row)
            self.assertEqual(events,[('install',False),'read'])
            self.assertIsNone(live.last_route)
            live.activate('adaptive')
            live.image('adaptive',row)
            self.assertEqual(events[-2:],['read',('install',True)])
            self.assertEqual(live.trace,[dict(id='example',challenger=True,cost=(217-255)/256)])
            self.assertIs(live.pipe.kwargs['prompt_embeds'],t5)
            self.assertIs(live.pipe.kwargs['pooled_prompt_embeds'],clip)
            self.assertEqual([live.pipe.kwargs[k] for k in ('height','width','max_sequence_length',
                             'num_inference_steps','guidance_scale')],[1024,1024,256,4,0.])
            self.assertEqual(live.pipe.kwargs['generator'].initial_seed(),65)
            # Each dynamic call pays installation; zero cost retains the unit gain.
            t5.zero_()
            live.image('adaptive',row)
            live.image('adaptive',row)
            self.assertEqual(events[-4:],['read',('install',False),'read',('install',False)])
            with self.assertRaises(ValueError):
                live.image('challenger',row)

    def test_foreign_or_altered_routes_and_nonfinite_costs_rejected(self):
        row = dict(id='x')
        item = dict(id='x',challenger=False,cost=.1)
        native.check_route(item,row,False,.1+1e-11)
        for changed,high,cost in [(dict(item,id='y'),False,.1),(dict(item,challenger=0),False,.1),
                                  (item,False,-1.),(item,True,-.1),(item,False,None),
                                  (dict(item,cost=float('nan')),False,.1),(item,False,.2)]:
            with self.assertRaises((TypeError,ValueError)):
                native.check_route(changed,row,high,cost)

    def test_row_resume_regenerates_damage_and_rejects_cross_run_inputs(self):
        row = dict(id='abc',seed=15,filename='one')
        result = Image.new('RGB',(1024,1024),'navy')
        class Live:
            def activate(self,arm):
                self.arm = arm
            def image(self,arm,row):
                self.last_route = dict(id=row['id'],challenger=False,cost=.2,t5_bf16_sha256='text')
                return result
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            live = Live()
            pair = native.physical_row(folder,row,False,.2,'text','run',live,'process1')
            self.assertEqual(native.physical_row(folder,row,False,.2,'text','run'),pair)
            self.assertEqual(pair[1],'process1')
            with self.assertRaises(ValueError):
                native.physical_row(folder,row,True,-.2,'text','run',live,'process2')
            path = folder/'images/adaptive/one.png'
            path.write_bytes(b'partial')
            with self.assertRaises(ValueError):
                native.physical_row(folder,row,False,.2,'text','run')
            replacement = native.physical_row(folder,row,False,.2,'text','run',live,'process2')
            self.assertNotEqual(pair[0],replacement[0])
            self.assertEqual(native.physical_row(folder,row,False,.2,'text','run'),replacement)
            for wrong,r in [('other',row),('run',dict(row,seed=3)),('run',dict(row,id='elsewhere'))]:
                with self.assertRaises(ValueError):
                    native.physical_row(folder,r,False,.2,'text',wrong,live,'process3')

    def test_pixel_metrics_distinguish_repeat_noise_from_exact_pixels(self):
        white = Image.new('RGB',(1024,1024),'white')
        black = Image.new('RGB',(1024,1024),'black')
        self.assertEqual(native.pixels(white,white)['rms_0_255'],0.)
        diff = native.pixels(black,white)
        self.assertFalse(diff['exact'])
        self.assertEqual(diff['mean_abs_0_255'],255.)
        self.assertEqual(diff['max_abs_0_255'],255.)


if __name__=='__main__':
    unittest.main()
