"""CPU fixtures for 50 paired calls, independent unit repeats, fixed-input replay and resume."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

import flux_dev_floor_trajectory as diag


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.floor='unit'
        self.dtype=torch.bfloat16

    def forward(self,x):
        return (x+{'unit':.0625,'p13':.125,'p7':.25}[self.floor]).to(self.dtype)


class Transformer(nn.Module):
    def __init__(self,ff):
        super().__init__()
        self.transformer_blocks=nn.ModuleList([nn.Module(),nn.Module()])
        self.transformer_blocks[1].ff_context=ff
        self.duplicate=False

    def forward(self,hidden_states,timestep,guidance):
        ff=self.transformer_blocks[1].ff_context
        out=ff(hidden_states)
        if self.duplicate:
            out=ff(out)
        return out


class Live:
    def __init__(self,spec):
        self.spec=spec
        self.ff=FeedForward()
        self.pipe=SimpleNamespace(transformer=Transformer(self.ff),scheduler=SimpleNamespace(timesteps=spec['timesteps']))
        self.calls=Counter()
        self.fail_call=None

    def activate(self,state):
        self.ff.floor=state

    def image(self,state,row):
        if self.ff.floor!=state:
            raise ValueError('Wrong fixture state')
        self.calls[state]+=1
        if self.fail_call==(state,self.calls[state]):
            raise RuntimeError('fixture interruption')
        _,t,w=self.spec['shape']
        x=(torch.ones((1,t,w))*row['seed']).bfloat16()
        for j,ts in enumerate(self.spec['model_timesteps']):
            self.pipe.scheduler.step_index=None if j==0 else j
            x=self.pipe.transformer(hidden_states=x,timestep=torch.tensor([ts],dtype=torch.bfloat16),
                                   guidance=torch.tensor([3.5],dtype=torch.bfloat16))
        value=min(255,int(x.float().mean()*4))
        return Image.new('RGB',(8,8),(value,0,0))


class Evaluator:
    def fid_features(self,paths):
        x=np.zeros((len(paths),2048),dtype=np.float32)
        for i,p in enumerate(paths):
            with Image.open(p) as im:
                x[i,0]=im.getpixel((0,0))[0]
        return x


def fixture(n):
    row=dict(id='toy-prompt',seed=1,filename='toy')
    noise=torch.ones((1,2,3),dtype=torch.bfloat16)
    ts=torch.linspace(1000.,80.,n)
    spec=dict(shape=[n,2,3],steps=n,timesteps=ts.tolist(),model_timesteps=(ts.bfloat16()/1000).float().tolist(),
              guidance=3.5,resolution=8,periods_zero_based_half_open=dict(early=[0,1],middle=[1,2],late=[2,n],all=[0,n]),
              physical_sha256={a:a+'-physical' for a in ('unit','p13','p7')},
              rows=[dict(id=row['id'],seed=row['seed'],initial_latent_sha256=diag.floor.tensor_digest(noise))])
    return spec,row


class Trajectory(TestCase):
    def test_observes_input_and_output_on_all_50_steps_and_removes_hooks(self):
        spec,row=fixture(50)
        live=Live(spec)
        render=lambda:live.image('unit',row)
        _,captured,ticks=diag.observe(live.pipe,live.ff,render,spec,spec['rows'][0]['initial_latent_sha256'])
        self.assertEqual(len(ticks),50)
        self.assertEqual(captured['input'].shape,(50,2,3))
        self.assertTrue(torch.equal(captured['input'][1:],captured['output'][:-1]))
        self.assertEqual(captured['output'][0,0,0],1.0625)
        self.assertFalse(live.ff._forward_hooks)
        self.assertFalse(live.ff._forward_pre_hooks)
        self.assertFalse(live.pipe.transformer._forward_pre_hooks)
        live.pipe.transformer.duplicate=True
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            diag.observe(live.pipe,live.ff,render,spec,spec['rows'][0]['initial_latent_sha256'])
        self.assertFalse(live.ff._forward_hooks)
        self.assertFalse(live.pipe.transformer._forward_pre_hooks)

    def test_wrong_noise_or_timestep_rejected(self):
        spec,row=fixture(3)
        live=Live(spec)
        with self.assertRaisesRegex(ValueError,'noise'):
            diag.observe(live.pipe,live.ff,lambda:live.image('unit',row),spec,'wrong')
        wrong=dict(spec,model_timesteps=[0.,0.,0.])
        with self.assertRaisesRegex(ValueError,'timestep'):
            diag.observe(live.pipe,live.ff,lambda:live.image('unit',row),wrong,spec['rows'][0]['initial_latent_sha256'])

    def test_fixed_native_and_teacher_use_same_inputs_and_restore_unit(self):
        spec,row=fixture(3)
        live=Live(spec)
        x=torch.tensor([[[1.,2.,3.],[4.,5.,6.]]]*3).bfloat16()
        weights=[torch.eye(3).bfloat16(),torch.zeros(3).bfloat16(),torch.eye(3).bfloat16(),torch.ones(3).bfloat16()]
        banks=diag.fixed_predictions(x,live.ff,live,weights,'cpu')
        expected=torch.nn.functional.gelu(x,approximate='tanh')+1
        self.assertTrue(torch.equal(expected,banks['teacher']))
        for a,m in [('unit',.0625),('p13',.125),('p7',.25)]:
            self.assertTrue(torch.equal(banks[a],x+m))
        self.assertEqual(live.ff.floor,'unit')
        self.assertEqual(diag.squared_by_step(banks['unit'],x),[6*.0625**2]*3)

    def test_partial_prompt_resumes_and_readonly_replay_recomputes_all_sse_and_endpoints(self):
        with TemporaryDirectory() as tmp, patch.object(diag,'OUT',Path(tmp)):
            spec,row=fixture(4)
            live=Live(spec)
            weights=[torch.eye(3).bfloat16(),torch.zeros(3).bfloat16(),torch.eye(3).bfloat16(),torch.zeros(3).bfloat16()]
            live.fail_call=('unit',2)
            def run(verify):
                return diag.row_diagnostic(0,row,spec,'run',None if verify else live,None if verify else weights,Evaluator(),verify)
            with self.assertRaisesRegex(RuntimeError,'interruption'):
                run(False)
            file=Path(tmp)/'rows/toy/unit.safetensors'
            stamp=file.stat().st_mtime_ns
            first=run(False)
            counts=live.calls.copy()
            second=run(True)
            self.assertEqual(first,second)
            self.assertEqual(file.stat().st_mtime_ns,stamp)
            self.assertEqual(live.calls,counts)
            self.assertEqual(counts,{'unit':3,'p13':1,'p7':1})
            self.assertEqual(first['free_running_vs_unit']['repeat']['output']['sums']['all'],0.)
            self.assertEqual(first['capture_vs_fixed_unit_sse']['sums']['all'],0.)
            self.assertGreater(first['free_running_vs_unit']['p7']['input']['sums']['all'],0.)
            self.assertGreater(first['endpoint_l2_vs_unit']['p7'],first['endpoint_l2_vs_unit']['repeat'])
            self.assertIsNone(diag.summarize([first],spec['periods_zero_based_half_open'])['endpoint_vs_trajectory']['p7']['descriptive_spearman'])
            cost=diag.cost('run',spec,[row])
            self.assertEqual((cost['ordinary_native_images'],cost['ordinary_denoiser_calls'],cost['fixed_native_ff_calls'],
                              cost['fixed_bf16_teacher_ff_calls'],cost['endpoint_images']),(4,16,12,4,4))
            self.assertEqual(len(cost['unresolved_attempts']),1)
            file.write_bytes(b'invalid trace')
            with self.assertRaisesRegex(ValueError,'ordinary trace'):
                run(True)

    def test_order_retains_unit_first_and_rotates_the_other_arms(self):
        orders=[diag.row_order(i) for i in range(4)]
        self.assertTrue(all(order[0]=='unit' and len(set(order))==4 for order in orders))
        self.assertEqual(len(set(tuple(order) for order in orders)),3)

if __name__=='__main__':
    main()
