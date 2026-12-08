from types import SimpleNamespace
import unittest
from unittest.mock import patch

from diffusers import FlowMatchEulerDiscreteScheduler, FluxPipeline
from PIL import Image
import torch

import flux_error_grid_capture as cap


class FakeTransformer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(.25,dtype=torch.bfloat16))

    def forward(self,hidden_states,timestep,**_):
        return (hidden_states*self.scale + timestep,)


class CaptureTest(unittest.TestCase):
    def test_stock_trace_validates_and_replays_same_inputs(self):
        row = cap.read(cap.OUT/'calibration.json')[0]
        pipe = SimpleNamespace(transformer=FakeTransformer(),vae_scale_factor=8,
                               _prepare_latent_image_ids=FluxPipeline._prepare_latent_image_ids,
                               _pack_latents=FluxPipeline._pack_latents,
                               scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(
                                   cap.ROOT/'artifacts/models/flux/scheduler',local_files_only=True))
        emb = torch.load(cap.cached_path(row),map_location='cpu',weights_only=True)['kwargs']

        def ordinary(p,row):
            x, ids = FluxPipeline.prepare_latents(p,1,16,1024,1024,torch.bfloat16,torch.device('cpu'),
                                                 torch.Generator('cpu').manual_seed(row['seed']))
            p.scheduler.set_timesteps(sigmas=[1.,.75,.5,.25],device='cpu')
            with torch.inference_mode():
                for t in p.scheduler.timesteps:
                    v = p.transformer(hidden_states=x,timestep=t.expand(1).to(x.dtype)/1000,guidance=None,
                                      pooled_projections=emb['pooled_prompt_embeds'],encoder_hidden_states=emb['prompt_embeds'],
                                      txt_ids=torch.zeros(256,3,dtype=x.dtype),img_ids=ids,joint_attention_kwargs=None,
                                      return_dict=False)[0]
                    x = p.scheduler.step(v,t,x,return_dict=False)[0]
            return Image.new('RGB',(1024,1024))

        with patch.object(cap,'image',side_effect=ordinary):
            packet=cap.capture(pipe,row)
        cap.validate(packet,row,pipe.scheduler.config)
        self.assertTrue(torch.equal(cap.replay(pipe,packet),packet['velocity']))
        packet['post_sha256'][-1]='0'*64
        with self.assertRaisesRegex(ValueError,'Euler replay'):
            cap.validate(packet,row,pipe.scheduler.config)


if __name__=='__main__':
    unittest.main()
