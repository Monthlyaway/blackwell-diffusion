"""Full PixArt trajectory VJP for two shared native K/V gains.

Capture uses ordinary deployment. Each reverse step reconstructs the actual DPM-Solver++
state (including the shifted converted-model-output history) and checks the scheduler and
CFG outputs bitwise. The transformer uses one checkpointed step graph at a time. Native
activation/weight VJPs come from the caller's physical-weight STE context. Native forwards
may differ between invocations. Capture all block boundaries to evaluate each block at its
original input, or save only step boundaries to use less host memory. Inner block activations
are recomputed in either case. No derivative is taken through quantization decisions.
"""
from contextlib import ExitStack, contextmanager
from functools import wraps
import hashlib
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from blackwell_quant.runtime import generate_one
from pixart_clean_vjp import decoded_rgb_uint8


def host(tensor):
    return tensor.detach().to(device='cpu', copy=True)


def move(tensor, device):
    result = tensor.detach().to(device)
    return result.clone() if result.is_inference() else result


def exact(name, actual, expected):
    if actual.dtype != expected.dtype or actual.shape != expected.shape or not torch.equal(actual.detach(), expected):
        raise ValueError(f'Ordinary trajectory and replay differ at {name}')


def cfg_prediction(pred, channels, guidance):
    if pred.ndim != 4 or pred.shape[0] % 2 or pred.shape[1] != 2 * channels or guidance <= 1:
        raise ValueError('Expected two CFG branches with noise and learned sigma channels')
    uncond, cond = pred.chunk(2)
    return (uncond + guidance * (cond - uncond)).chunk(2, dim=1)[0]


def kv_signature(transformer):
    digest = hashlib.sha256()
    for block in transformer.transformer_blocks:
        for module in (block.attn2.to_k, block.attn2.to_v):
            weight = module.native.proj_up if hasattr(module, 'native') else module.weight
            raw = weight.detach().contiguous().view(torch.uint8).cpu().numpy()
            digest.update(raw.tobytes())
    return digest.hexdigest()


def check_solver(scheduler):
    cfg = scheduler.config
    if (type(scheduler).__name__ != 'DPMSolverMultistepScheduler' or cfg.algorithm_type != 'dpmsolver++'
            or cfg.solver_order != 2 or cfg.solver_type != 'midpoint' or cfg.prediction_type != 'epsilon'
            or cfg.thresholding):
        raise ValueError('Expected PixArt deterministic second-order DPM-Solver++ with epsilon prediction')


def capture_trajectory(pipe, row, steps=20, resolution=1024, *, capture_blocks=False):
    """Return a CPU tensor dictionary and the original ordinary-deployment PIL image."""
    transformer = pipe.transformer
    scheduler = pipe.scheduler
    check_solver(scheduler)
    trace = dict(steps=[], guidance=4.5, capture_blocks=capture_blocks, kv_sha256=kv_signature(transformer))

    def pre_transformer(module, args, kw):
        if (len(args) != 1 or set(kw) != {'encoder_hidden_states','encoder_attention_mask','timestep',
                'added_cond_kwargs','return_dict'} or kw['return_dict'] is not False
                or kw['added_cond_kwargs'] != {'resolution':None, 'aspect_ratio':None}):
            raise ValueError('Unexpected PixArt transformer inputs')
        if 'conditioning' not in trace:
            trace['conditioning'] = {k:host(kw[k]) for k in ('encoder_hidden_states','encoder_attention_mask')}
        else:
            for k, v in trace['conditioning'].items():
                exact(k, kw[k], v.to(kw[k].device))
        trace['steps'].append(dict(model_x=host(args[0]), model_t=host(kw['timestep']), blocks=[]))

    def prediction(module, args, output):
        trace['steps'][-1]['prediction'] = host(output[0])

    def block_input(module, args):
        trace['steps'][-1]['blocks'].append(host(args[0]))

    def last_output(module, args, output):
        trace['steps'][-1]['block_final'] = host(output)

    def decoded(module, args, output):
        if 'decoded' in trace:
            raise ValueError('Expected a single VAE decoder call')
        trace['decoded'] = host(output)

    original_step = scheduler.step

    @wraps(original_step)
    def step(model_output, timestep, sample, *args, **kwargs):
        item = trace['steps'][-1]
        if 'x_t' in item or 'prediction' not in item:
            raise ValueError('Unexpected scheduler/transformer call order')
        if 'timesteps' not in trace:
            trace.update(timesteps=host(scheduler.timesteps), sigmas=host(scheduler.sigmas))
        item.update(x_t=host(sample), guided=host(model_output), t=host(timestep),
                    index=scheduler.step_index, lower=scheduler.lower_order_nums,
                    history=[host(v) if v is not None else None for v in scheduler.model_outputs])
        output = original_step(model_output, timestep, sample, *args, **kwargs)
        item.update(next=host(output[0]), converted=host(scheduler.model_outputs[-1]))
        return output

    with ExitStack() as stack:
        stack.enter_context(transformer.register_forward_pre_hook(pre_transformer, with_kwargs=True))
        stack.enter_context(transformer.register_forward_hook(prediction))
        stack.enter_context(pipe.vae.decoder.register_forward_hook(decoded))
        if capture_blocks:
            for block in transformer.transformer_blocks:
                stack.enter_context(block.register_forward_pre_hook(block_input))
            stack.enter_context(transformer.transformer_blocks[-1].register_forward_hook(last_output))
        stack.enter_context(patch.object(scheduler, 'step', step))
        image = generate_one(pipe, 'pixart', row, resolution, steps)
    if (len(trace['steps']) != steps or len(trace['timesteps']) != steps
            or not np.array_equal(np.asarray(image),decoded_rgb_uint8(trace['decoded'])[0])):
        raise ValueError('Unexpected trajectory or decoded image')
    for i, item in enumerate(trace['steps']):
        exact('model timestep', item['model_t'], item['t'].expand(len(item['model_t'])))
        exact('duplicated CFG latent', item.pop('model_x'), torch.cat([item['x_t']] * 2))
        if item['index'] != (None if i == 0 else i) or (capture_blocks and len(item['blocks']) != len(transformer.transformer_blocks)):
            raise ValueError('Incomplete solver or block capture')
        if i:
            exact('adjacent trajectory states', item['x_t'], trace['steps'][i-1]['next'])
            exact('converted-model-output history', item['history'][-1], trace['steps'][i-1]['converted'])
    trace['x0'] = trace['steps'][-1]['next']
    return trace, image


def scheduler_vjp(solver, item, sample_cotangent, history_cotangents):
    """Differentiate one (sample, epsilon, history) -> (next sample, shifted history) transition."""
    device = sample_cotangent.device
    x = move(item['x_t'],device).requires_grad_()
    eps = move(item['guided'],device).requires_grad_()
    history = [move(v,device).requires_grad_() if v is not None else None for v in item['history']]
    solver._step_index = item['index']
    solver.lower_order_nums = item['lower']
    solver.model_outputs = list(history)
    y, = solver.step(eps, move(item['t'],device), x, return_dict=False)
    exact('scheduler latent', y, move(item['next'],device))
    exact('converted model output', solver.model_outputs[-1], move(item['converted'],device))
    outputs, seeds = [y], [sample_cotangent.to(y)]
    for h, v in zip(solver.model_outputs,history_cotangents,strict=True):
        if v is not None:
            if h is None:
                raise ValueError('Cotangent for a nonexistent solver history entry')
            outputs.append(h)
            seeds.append(v.to(h))
    inputs = [x, eps, *(v for v in history if v is not None)]
    grad = torch.autograd.grad(outputs,inputs,seeds,allow_unused=True)
    if grad[0] is None or grad[1] is None:
        raise ValueError('Disconnected solver derivative')
    history_grad = iter(grad[2:])
    solver.model_outputs = [None] * len(history)
    return grad[0], grad[1], [next(history_grad) if v is not None else None for v in history]


class CapturedPrimal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, recomputed, captured):
        return captured

    @staticmethod
    def backward(ctx, cotangent):
        return cotangent, None


def relative_l2(x, y):
    with torch.no_grad():
        a, b = x.float(), y.float()
        return float((a-b).norm()/b.norm().clamp_min(1e-20))


@contextmanager
def anchored_blocks(transformer, item, errors):
    def restore(tensor, captured, key):
        saved = move(captured,tensor.device)
        if key not in errors:
            errors[key] = relative_l2(tensor,saved)
        return CapturedPrimal.apply(tensor,saved)

    with ExitStack() as stack:
        if item['blocks']:
            for index, (block, captured) in enumerate(zip(transformer.transformer_blocks,item['blocks'],strict=True)):
                def before(module, args, captured=captured, key=index):
                    return (restore(args[0],captured,key), *args[1:])
                stack.enter_context(block.register_forward_pre_hook(before))

            def after(module, args, out):
                return restore(out,item['block_final'],len(item['blocks']))

            stack.enter_context(transformer.transformer_blocks[-1].register_forward_hook(after))
        yield


def checkpoint_block(module, *inputs):
    return checkpoint(module,*inputs,use_reentrant=False)


def trajectory_vjp(pipe, trace, final_x0_cotangent, gains):
    """Return summed physical K/V gain VJP as CPU float64[2], plus ascending per-step diagnostics.

    Call inside the same gain binding as capture. Native VJP hooks must span both the forward
    and the backward parts of this call. The transformer's global weights must be frozen.
    """
    if torch.is_inference_mode_enabled():
        raise ValueError('Leave torch.inference_mode before computing the VJP')
    if (gains.shape != (2,) or gains.dtype != torch.float32 or not gains.is_leaf or not gains.requires_grad
            or not torch.isfinite(gains).all()):
        raise ValueError('Expected one finite FP32 leaf containing both gains')
    transformer = pipe.transformer
    if transformer.training or any(p.requires_grad and p is not gains for p in transformer.parameters()):
        raise ValueError('The transformer must be frozen and in evaluation mode')
    if kv_signature(transformer) != trace['kv_sha256']:
        raise ValueError('Physical K/V weights changed since capture')
    if final_x0_cotangent.shape != trace['x0'].shape or not torch.isfinite(final_x0_cotangent).all():
        raise ValueError('Invalid terminal latent cotangent')
    check_solver(pipe.scheduler)
    device = gains.device
    solver = type(pipe.scheduler).from_config(pipe.scheduler.config)
    solver.set_timesteps(len(trace['steps']),device=device)
    exact('schedule timesteps', solver.timesteps.cpu(),trace['timesteps'])
    exact('schedule sigmas', solver.sigmas.cpu(),trace['sigmas'])
    conditioning = {k:move(v,device) for k,v in trace['conditioning'].items()}
    adjoint = move(final_x0_cotangent,device)
    history_v = [None] * solver.config.solver_order
    total = torch.zeros(2,dtype=torch.float64)
    audits = []
    with torch.enable_grad(), ExitStack() as stack:
        stack.enter_context(patch.object(transformer,'gradient_checkpointing',True))
        stack.enter_context(patch.object(transformer,'_gradient_checkpointing_func',checkpoint_block,create=True))
        for i in reversed(range(len(trace['steps']))):
            item = trace['steps'][i]
            gx, geps, history_v = scheduler_vjp(solver,item,adjoint,history_v)
            actual_prediction = move(item['prediction'],device).requires_grad_()
            guided = cfg_prediction(actual_prediction,item['x_t'].shape[1],trace['guidance'])
            exact('CFG and variance-channel selection',guided,move(item['guided'],device))
            gpred, = torch.autograd.grad(guided,actual_prediction,geps)
            x = move(item['x_t'],device).requires_grad_()
            errors = {}
            with anchored_blocks(transformer,item,errors):
                pred, = transformer(torch.cat([x]*2), timestep=move(item['model_t'],device),
                    added_cond_kwargs={'resolution':None,'aspect_ratio':None}, return_dict=False, **conditioning)
                prediction_error = relative_l2(pred.detach(),actual_prediction.detach())
                gmodel, ggains = torch.autograd.grad(pred,(x,gains),gpred)
            adjoint = gx + gmodel
            gain_grad = ggains.detach().to('cpu',torch.float64)
            if not torch.isfinite(gain_grad).all() or not torch.isfinite(adjoint).all():
                raise FloatingPointError(f'Nonfinite trajectory VJP at step {i}')
            total += gain_grad
            audits.append(dict(step=i, gain_gradient=gain_grad.tolist(), prediction_relative_l2=prediction_error,
                               max_block_boundary_relative_l2=max(errors.values()) if errors else None,
                               latent_cotangent_l2=float(adjoint.float().norm())))
    audits.reverse()
    return total, dict(steps=audits, per_step_gains=[s['gain_gradient'] for s in audits],
                       capture_blocks=trace['capture_blocks'], kv_sha256=trace['kv_sha256'],
                       initial_latent_cotangent_l2=float(adjoint.float().norm()),
                       gradient_checkpointing='one step, non-reentrant checkpoint per transformer block',
                       scheduler='exact primal checks at every step, reverse through converted-output history')
