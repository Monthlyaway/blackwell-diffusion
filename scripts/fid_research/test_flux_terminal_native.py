"""Exercise the installed ordinary FluxPipeline with tiny CPU stand-ins for the two networks."""
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch
import json

import numpy as np
import torch
from diffusers import ConfigMixin, FlowMatchEulerDiscreteScheduler, FluxPipeline, ModelMixin
from torch import nn

from blackwell_quant.flux_fused import flux_group_specs
from flux_terminal_native import BASE, MODEL_TIMES, TerminalFlux


ROOT = Path(__file__).resolve().parents[2]
ROW = dict(id='x', filename='x01', prompt='an apple on a table', seed=19)
PROBE = (.75,1.125)


class TinyTransformer(ModelMixin,ConfigMixin):
    def __init__(self):
        super().__init__()
        self.register_to_config(in_channels=64, guidance_embeds=False)
        self.calls = []
        self.fail_last = False
        self.seen_context = None
        for name,_,_ in flux_group_specs():
            prefix = self
            for element in name.split('.'):
                if not hasattr(prefix,element):
                    prefix.add_module(element,nn.Module())
                prefix = getattr(prefix,element)
            prefix.proj_up = nn.Parameter(torch.linspace(.25,1.25,32,dtype=torch.bfloat16)[None])
            prefix.rank, prefix.precision = 32,'nvfp4'

    @contextmanager
    def cache_context(self,name):
        self.seen_context = name
        try:
            yield
        finally:
            self.seen_context = None

    def forward(self, *, hidden_states, timestep, pooled_projections, encoder_hidden_states, txt_ids,
                img_ids, guidance, joint_attention_kwargs, return_dict):
        attn = self.get_submodule('single_transformer_blocks.37.attn.to_out').proj_up
        ff = self.get_submodule('single_transformer_blocks.37.mlp_fc2').proj_up
        self.calls.append((float(timestep[0]),attn[0,0].item(),ff[0,0].item(),
                           len(self._forward_pre_hooks),self.seen_context))
        if float(timestep[0])==.25 and self.fail_last:
            raise RuntimeError('fourth-call failure')
        assert guidance is None and joint_attention_kwargs=={} and return_dict is False and self.seen_context=='cond'
        return (hidden_states*.25+attn[0,0]*2+ff[0,0]+pooled_projections[0,0]*encoder_hidden_states[0,0,0],)


class TinyVAE(ModelMixin,ConfigMixin):
    def __init__(self):
        super().__init__()
        self.register_to_config(block_out_channels=[16]*4,scaling_factor=.75,shift_factor=.35)
        self.marker = nn.Parameter(torch.ones(1,dtype=torch.bfloat16))

    def decode(self,x,return_dict):
        assert return_dict is False
        return (nn.functional.interpolate(x[:,:3].float().tanh(),scale_factor=8,mode='nearest'),)


class FakeCampaign:
    def __init__(self,control='custom'):
        self.design = json.loads((ROOT/'results/flux/direct_fid_gains_v1/design.json').read_text())
        self.control = control
        tr = TinyTransformer()
        self.pipe = FluxPipeline(transformer=tr, vae=TinyVAE(),scheduler=FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=1000,use_dynamic_shifting=False,shift=1),text_encoder=None,tokenizer=None,
            text_encoder_2=None,tokenizer_2=None)
        self.pipe.set_progress_bar_config(disable=True)
        self.layers = {}
        for name,_,_ in flux_group_specs():
            q = tr.get_submodule(name).proj_up
            self.layers[name] = (int('.attn.' not in name),q,q.detach().clone())

    def image(self,row):
        if row['prompt']!=ROW['prompt']:
            raise ValueError('unregistered test prompt')
        return self.pipe(prompt_embeds=torch.ones(1,256,4096,dtype=torch.bfloat16),
                         pooled_prompt_embeds=torch.ones(1,768,dtype=torch.bfloat16)*.25,
                         guidance_scale=0,max_sequence_length=256,height=1024,width=1024,num_inference_steps=4,
                         generator=torch.Generator(device='cpu').manual_seed(row['seed'])).images[0]


class TerminalTests(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.c = FakeCampaign()
        self.b = TerminalFlux(self.c)
        self.b.prepare([PROBE])
        self.tr = self.c.pipe.transformer

    def intact(self):
        self.assertTrue(all(self.tr.get_submodule(name).proj_up is v[1] for name,v in self.c.layers.items()))
        self.assertEqual(len(self.tr._forward_pre_hooks)+len(self.tr._forward_hooks),0)

    def test_ordinary_weights_timing_hooks_and_exception(self):
        self.b.ordinary(ROW,BASE)
        self.assertTrue(all(n==0 for _,_,_,n,_ in self.tr.calls))
        self.tr.calls.clear()
        self.b.ordinary(ROW,PROBE)
        self.assertEqual([x[0] for x in self.tr.calls], MODEL_TIMES)
        self.assertEqual([(a,b) for _,a,b,_,_ in self.tr.calls],[(.25,.25)]*3+[(.1875,.28125)])
        self.assertTrue(all(n==1 for _,_,_,n,_ in self.tr.calls))
        self.intact()
        self.tr.fail_last = True
        with self.assertRaisesRegex(RuntimeError,'fourth-call'):
            self.b.ordinary(ROW,PROBE)
        self.intact()
        with self.assertRaisesRegex(RuntimeError,'fourth-call'):
            self.b.capture(ROW)
        self.intact()

    def test_physical_bf16_rounding_and_alias_fingerprint(self):
        self.b.prepare([(1.+1e-10,1),(.96177,1),(.96177,1)])
        self.assertEqual(self.b.fingerprint(BASE),self.b.fingerprint((1.+1e-10,1)))
        self.assertEqual(len(self.b.fingerprint(PROBE)),64)
        self.assertEqual(self.b.fingerprint(BASE),self.b.static_fingerprint(BASE))
        self.assertNotEqual(self.b.fingerprint(PROBE),self.b.static_fingerprint(PROBE))
        self.assertNotEqual(self.b.fingerprint(BASE),self.b.fingerprint(PROBE))
        with self.b._switched((.96177,1)):
            for name,(family,orig,current) in self.c.layers.items():
                now = self.tr.get_submodule(name).proj_up
                if family==0:
                    self.assertTrue(torch.equal(now,(current.float()*.96177).bfloat16()))
                    self.assertIsNot(now,orig)
                else:
                    self.assertIs(now,orig)
        self.intact()

    def test_portable_cache_recorded_noise_and_independent_suffix(self):
        cap,original = self.b.capture(ROW)
        self.assertEqual(len(self.tr.calls),4)
        self.intact()
        expected = self.b.ordinary(ROW,PROBE)
        self.assertFalse(np.array_equal(expected, original))
        buf = BytesIO()
        torch.save(cap,buf)
        buf.seek(0)
        saved = torch.load(buf,weights_only=True)
        fresh = TerminalFlux(FakeCampaign())
        fresh.prepare([PROBE])
        tr = fresh.transformer
        for payload in saved['inputs'].values():
            self.assertEqual(payload.device.type,'cpu')
        self.assertEqual(self.b.fingerprint(PROBE),fresh.fingerprint(PROBE))
        self.assertTrue(np.array_equal(fresh.replay(ROW,saved,BASE,recorded=True),original))
        self.assertEqual(len(tr.calls),0)
        self.assertTrue(np.array_equal(fresh.replay(ROW,saved,BASE),original))
        self.assertTrue(np.array_equal(fresh.replay(ROW,saved,PROBE),expected))
        self.assertEqual(len(tr.calls),2)
        self.assertEqual([x[0] for x in tr.calls],[.25,.25])
        self.assertEqual(fresh.pipe.scheduler.step_index,None)
        tr.fail_last = True
        with self.assertRaisesRegex(RuntimeError,'fourth-call'):
            fresh.replay(ROW,saved,PROBE)
        self.assertTrue(all(tr.get_submodule(n).proj_up is v[1] for n,v in fresh.campaign.layers.items()))

    def test_cache_binding_and_invalid_use(self):
        cap,_ = self.b.capture(ROW)
        with self.assertRaises(ValueError):
            self.b.replay(dict(ROW,seed=20),cap,BASE)
        with self.assertRaises(ValueError):
            self.b.replay(ROW,cap,PROBE,recorded=True)
        with self.assertRaises(ValueError):
            TerminalFlux(FakeCampaign(control='official')).replay(ROW,cap,BASE)
        modified = dict(cap,inputs=dict(cap['inputs'],pooled_projections=cap['inputs']['pooled_projections']+1.))
        with self.assertRaisesRegex(ValueError,'content mismatch'):
            self.b.replay(ROW,modified,BASE)
        self.c.pipe.scheduler.register_to_config(stochastic_sampling=True)
        with self.assertRaisesRegex(ValueError,'deterministic'):
            TerminalFlux(self.c)

    def test_wrong_call_count_rolls_back(self):
        # Run just the real image entry point, then force an extra real model call.
        cap,_ = self.b.capture(ROW)
        real = self.c.image
        def bad(row):
            value=real(row)
            self.tr(hidden_states=cap['inputs']['hidden_states'])
            return value
        with patch.object(self.c,'image',bad), self.assertRaisesRegex(ValueError,'fifth transformer call'):
            self.b.ordinary(ROW,PROBE)
        self.intact()


if __name__=='__main__':
    main()
