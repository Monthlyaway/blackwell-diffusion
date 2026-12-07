"""CPU checks of full-trajectory CFG, multistep history and checkpointed PixArt reverse replay."""
from contextlib import ExitStack
from pathlib import Path
import unittest
from unittest.mock import patch

from diffusers import AutoencoderKL, DPMSolverMultistepScheduler, PixArtSigmaPipeline, PixArtTransformer2DModel
import torch

import pixart_trajectory_vjp as replay


SCHEDULER = Path(__file__).resolve().parents[2]/'artifacts/models/pixart/scheduler'


class TrajectoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_cfg_variance_and_latent_duplication(self):
        # Two distinct CFG samples per branch catch accidental interleaving along batch.
        raw = torch.arange(4*8*2*3,dtype=torch.float64).reshape(4,8,2,3).requires_grad_()
        c = torch.linspace(-.5,1,2*4*2*3,dtype=raw.dtype).reshape(2,4,2,3)
        guided = replay.cfg_prediction(raw,4,4.5)
        torch.testing.assert_close(guided, -3.5*raw[:2,:4]+4.5*raw[2:,:4])
        grad, = torch.autograd.grad(guided,raw,c)
        torch.testing.assert_close(grad[:2,:4],-3.5*c)
        torch.testing.assert_close(grad[2:,:4],4.5*c)
        self.assertTrue((grad[:,4:] == 0).all())
        with self.assertRaises(ValueError):
            replay.cfg_prediction(raw[:,:4],4,4.5)

    def test_exact_discrete_solver_adjoint(self):
        # Independent epsilons let us compare the derivative at every individual evaluation.
        # Both short schedules and the actual 20-step lower-order-final schedule are included.
        for dtype in (torch.float32, torch.bfloat16):
            for n in (2, 5, 20):
                with self.subTest(n=n,dtype=dtype):
                    torch.manual_seed(111+n)
                    solver = DPMSolverMultistepScheduler.from_pretrained(SCHEDULER)
                    solver.set_timesteps(n)
                    x = torch.randn(1,4,4,4,dtype=dtype,requires_grad=True)
                    initial = x
                    predictions, items = [], []
                    for t in solver.timesteps:
                        eps = torch.randn_like(x,requires_grad=True)
                        predictions.append(eps)
                        item = dict(x_t=x.detach(), guided=eps.detach(), t=t,
                                    index=solver.step_index, lower=solver.lower_order_nums,
                                    history=[v.detach() if v is not None else None for v in solver.model_outputs])
                        x, = solver.step(eps,t,x,return_dict=False)
                        item.update(next=x.detach(), converted=solver.model_outputs[-1].detach())
                        items.append(item)
                    cotangent = torch.randn_like(x)
                    ref = torch.autograd.grad(x,[initial,*predictions],cotangent)
                    solver.set_timesteps(n)
                    adjoint = cotangent
                    h = [None,None]
                    history_is_used = False
                    for i in reversed(range(n)):
                        adjoint, gp, h = replay.scheduler_vjp(solver,items[i],adjoint,h)
                        torch.testing.assert_close(gp,ref[i+1],rtol=0,atol=0)
                        history_is_used |= any(v is not None and v.abs().max() > 0 for v in h)
                    torch.testing.assert_close(adjoint,ref[0],rtol=0,atol=0)
                    if n > 2:
                        self.assertTrue(history_is_used)

    def test_full_pipeline_and_block_anchors(self):
        torch.manual_seed(421)
        transformer = PixArtTransformer2DModel(num_layers=2,num_attention_heads=2,attention_head_dim=16,
            cross_attention_dim=32,caption_channels=32,sample_size=8,interpolation_scale=1,use_additional_conditions=False)
        vae = AutoencoderKL(down_block_types=('DownEncoderBlock2D','DownEncoderBlock2D'),
            up_block_types=('UpDecoderBlock2D','UpDecoderBlock2D'),block_out_channels=(16,16),
            norm_num_groups=4,layers_per_block=1)
        pipe = PixArtSigmaPipeline(transformer=transformer.eval().requires_grad_(False),
            vae=vae.eval().requires_grad_(False),scheduler=DPMSolverMultistepScheduler.from_pretrained(SCHEDULER),
            text_encoder=None,tokenizer=None)
        pipe.set_progress_bar_config(disable=True)
        embedding = torch.randn(1,5,32)
        mask = torch.tensor([[1,1,1,0,0]])
        neg = torch.randn(1,5,32)
        negmask = torch.tensor([[1,0,0,0,0]])
        steps = 5
        gains = torch.tensor([.17,-.08],requires_grad=True)

        def generate(pipeline,_model,_row,resolution,n):
            with torch.inference_mode():
                return pipeline(prompt_embeds=embedding,prompt_attention_mask=mask,
                    negative_prompt_embeds=neg,negative_prompt_attention_mask=negmask,
                    height=resolution,width=resolution,num_inference_steps=n,guidance_scale=4.5,
                    use_resolution_binning=False,negative_prompt=None,
                    generator=torch.Generator(device='cpu').manual_seed(49)).images[0]

        def bind_gain(role):
            def hook(module,args,y):
                return y*(1+gains[role]*.3)
            return hook

        with ExitStack() as stack:
            stack.enter_context(patch.object(replay,'generate_one',generate))
            for block in transformer.transformer_blocks:
                stack.enter_context(block.attn2.to_k.register_forward_hook(bind_gain(0)))
                stack.enter_context(block.attn2.to_v.register_forward_hook(bind_gain(1)))
            compact,_ = replay.capture_trajectory(pipe,{},steps,16,capture_blocks=False)
            anchored,_ = replay.capture_trajectory(pipe,{},steps,16,capture_blocks=True)
            torch.testing.assert_close(anchored['x0'],compact['x0'],rtol=0,atol=0)
            x = compact['steps'][0]['x_t'].clone().requires_grad_()
            initial = x
            solver = DPMSolverMultistepScheduler.from_pretrained(SCHEDULER)
            solver.set_timesteps(steps)
            cond = {k:v.clone() for k,v in compact['conditioning'].items()}
            for item in compact['steps']:
                pred, = transformer(torch.cat([x]*2),timestep=item['model_t'].clone(),
                    added_cond_kwargs={'resolution':None,'aspect_ratio':None},return_dict=False,**cond)
                u,c = pred.chunk(2)
                eps = (u+4.5*(c-u)).chunk(2,1)[0]
                x, = solver.step(eps,item['t'].clone(),x,return_dict=False)
            torch.testing.assert_close(x,compact['x0'],rtol=0,atol=0)
            cotangent = torch.randn_like(x)
            g0,reference = torch.autograd.grad(x,(initial,gains),cotangent)
            self.assertTrue((reference.abs() > 1e-5).all())
            for trace in (compact,anchored):
                actual,audit = replay.trajectory_vjp(pipe,trace,cotangent,gains)
                torch.testing.assert_close(actual.float(),reference,rtol=2e-5,atol=2e-4)
                self.assertAlmostEqual(audit['initial_latent_cotangent_l2'],float(g0.norm()),delta=1e-4)
                self.assertEqual([e['step'] for e in audit['steps']],list(range(steps)))
                per_step = torch.tensor(audit['per_step_gains'],dtype=torch.float64)
                torch.testing.assert_close(per_step.sum(0),actual)
                self.assertTrue(all(e['prediction_relative_l2']==0 for e in audit['steps']))
                if trace['capture_blocks']:
                    self.assertTrue(all(e['max_block_boundary_relative_l2']==0 for e in audit['steps']))
                self.assertFalse(transformer.gradient_checkpointing)
            with torch.no_grad():
                transformer.transformer_blocks[0].attn2.to_v.weight[0,0].add_(1)
            with self.assertRaisesRegex(ValueError,'Physical K/V weights changed'):
                replay.trajectory_vjp(pipe,compact,cotangent,gains)


if __name__ == '__main__':
    unittest.main()
