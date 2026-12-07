"""CPU execution of the actual 20-step scheduler, checkpoint replay, and both gain contractions."""
from contextlib import contextmanager
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
import torch
from diffusers import DPMSolverMultistepScheduler

import pixart_gain_layer_contributions as layers
from pixart_kv_local_secant import NativeShadowKV
from pixart_native_vjp import _NativeFunction
import pixart_same_graph_secant as same
from pixart_trajectory_vjp import cfg_prediction, trajectory_vjp
from test_pixart_kv_local_secant import NAMES, fixture
from test_pixart_trajectory_vjp import SCHEDULER


@contextmanager
def replay_fixture():
    with fixture() as (pipe, ops, gains, trace), patch.object(layers,'LAYERS',NAMES), patch.object(same,'LAYERS',NAMES):
        tr = pipe.transformer
        pipe.scheduler = DPMSolverMultistepScheduler.from_pretrained(SCHEDULER)
        scheduler = pipe.scheduler
        scheduler.set_timesteps(20)
        tr.gradient_checkpointing = False
        shadow = NativeShadowKV(pipe,ops)
        def forward(x, *, encoder_hidden_states, encoder_attention_mask, timestep, added_cond_kwargs, return_dict):
            projected = tr.caption_projection(encoder_hidden_states).contiguous()
            def block(a, text):
                k,v = (ops.layers[name](text) for name in NAMES)
                # Shared K/V model output with a nonconstant Jacobian in latent and text.
                kv = (k[:, :3, :4].float().sin()*v[:, :3, :4].float().cos()).mean(1)[:,:,None,None]
                noise = .013*a + .07*(kv + .02*a).tanh()
                return torch.cat([noise, noise*.3],dim=1)
            y = tr._gradient_checkpointing_func(block,x,projected) if tr.gradient_checkpointing else block(x,projected)
            return (y,)
        with patch.object(tr,'forward',forward):
            gen = torch.Generator().manual_seed(529)
            x = torch.randn(1,4,2,2,generator=gen)
            dx = torch.randn(x.shape,generator=gen)
            trace.update(steps=[], timesteps=scheduler.timesteps.clone(), sigmas=scheduler.sigmas.clone(),
                         capture_blocks=False, guidance=4.5)
            with torch.no_grad(), ops.at(gains):
                for t in scheduler.timesteps:
                    pred, = tr(torch.cat([x]*2),timestep=t.expand(2),added_cond_kwargs={'resolution':None,'aspect_ratio':None},
                               return_dict=False,**trace['conditioning'])
                    eps = cfg_prediction(pred,4,trace['guidance'])
                    item = dict(t=t, model_t=t.expand(2), prediction=pred, x_t=x, guided=eps, blocks=[],
                                index=scheduler.step_index,lower=scheduler.lower_order_nums,history=list(scheduler.model_outputs))
                    x, = scheduler.step(eps,t,x,return_dict=False)
                    item.update(next=x,converted=scheduler.model_outputs[-1])
                    trace['steps'].append(item)
            trace['x0'] = x
            yield pipe,ops,gains,trace,shadow,dx


class SameGraphTest(TestCase):
    def test_original_graph_and_local_physical_slopes(self):
        with replay_fixture() as (pipe,ops,gains,trace,shadow,dx):
            n0 = ops.layers[NAMES[0]].native.calls
            with ops.at(gains):
                g0,t0 = trajectory_vjp(pipe,trace,dx,gains)
            raw_calls = ops.layers[NAMES[0]].native.calls - n0
            with shadow.at(trace,gains) as previous_audit:
                known,known_trajectory = trajectory_vjp(pipe,trace,dx,gains)
            n1 = ops.layers[NAMES[0]].native.calls
            actual,trajectory,observation = same.same_graph_vjp(pipe,shadow,trace,dx,gains,
                archived={'full':g0.tolist(),'trajectory_audit':t0})
            self.assertEqual(ops.layers[NAMES[0]].native.calls - n1, raw_calls + 2)
            self.assertTrue(torch.equal(g0,actual))
            self.assertEqual(t0,trajectory)
            self.assertEqual(observation['slope_audit'], previous_audit)
            self.assertTrue(all(v['equal'] for v in observation['ste_repeat'].values()))
            np.testing.assert_array_equal(known_trajectory['per_step_gains'],observation['local_per_step_gains'])
            np.testing.assert_array_equal(known.numpy(),observation['local_gradient'])
            self.assertGreater(np.linalg.norm(known.numpy()-actual.numpy()),1.e-5)
            np.testing.assert_array_equal(observation['local_layers']['values'],known_trajectory['per_step_gains'])
            self.assertEqual(observation['ste_layers']['values'], t0['per_step_gains'])
            self.assertEqual(observation['output_cotangents'], 20*len(NAMES))
            self.assertFalse(pipe.transformer.gradient_checkpointing)
            self.check_restored(ops,pipe)

    def check_restored(self,ops,pipe):
        self.assertFalse(ops._active)
        self.assertFalse(pipe.transformer._forward_pre_hooks)
        self.assertNotIn('apply',_NativeFunction.__dict__)
        for name,layer in ops.layers.items():
            self.assertFalse(layer._forward_hooks or layer._forward_pre_hooks)
            self.assertNotIn('forward',layer.__dict__)
            self.assertTrue(torch.equal(ops.kv[name][-1], layer.native.proj_up))

    def test_reject_mismatched_capture_and_cleanup_after_model_error(self):
        with replay_fixture() as (pipe,ops,gains,trace,shadow,dx):
            with self.assertRaisesRegex(ValueError,'probe center'):
                same.same_graph_vjp(pipe,shadow,dict(trace,kv_sha256='changed'),dx,gains)
            self.check_restored(ops,pipe)
            def bad(pipe,trace,dx,gains):
                item = trace['steps'][-1]
                kw = dict(trace['conditioning'],encoder_hidden_states=trace['conditioning']['encoder_hidden_states'] + 1)
                pipe.transformer(torch.cat([item['x_t']]*2),timestep=item['model_t'],
                                 added_cond_kwargs={'resolution':None,'aspect_ratio':None},return_dict=False,**kw)
            with patch.object(same,'trajectory_vjp',bad), self.assertRaisesRegex(ValueError,'different captions'):
                same.same_graph_vjp(pipe,shadow,trace,dx,gains)
            self.check_restored(ops,pipe)

    def test_duplicate_and_missing_output_observation(self):
        with replay_fixture() as (pipe,ops,gains,trace,shadow,dx):
            module = ops.layers[NAMES[0]]
            original = module.register_forward_hook
            def twice(function,**kw):
                def duplicate(m,a,out):
                    function(m,a,out)
                    function(m,a,out)
                return original(duplicate,**kw)
            with patch.object(module,'register_forward_hook',twice), self.assertRaisesRegex(ValueError,'Duplicate'):
                same.same_graph_vjp(pipe,shadow,trace,dx,gains)
            self.check_restored(ops,pipe)
            def ignore(function,**kw):
                return original(lambda *a: None,**kw)
            with patch.object(module,'register_forward_hook',ignore), self.assertRaisesRegex(ValueError,'output cotangents observed'):
                same.same_graph_vjp(pipe,shadow,trace,dx,gains)
            self.check_restored(ops,pipe)


if __name__ == '__main__':
    torch.set_num_threads(2)
    main()
