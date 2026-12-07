"""Contract actual native K/V output slopes with the same cotangents as the original full STE."""
from contextlib import ExitStack

import numpy as np
import torch

from pixart_gain_layer_contributions import layer_contributions
from pixart_kv_local_secant import _slope_audit
from pixart_text_kv_calibrate import LAYERS
from pixart_trajectory_vjp import kv_signature, trajectory_vjp


@torch.no_grad()
def _physical_slopes(shadow, trace):
    projected, mask = shadow._captions(trace)
    slopes, moments = {}, []
    with shadow.ops.at(shadow.center):
        if kv_signature(shadow.transformer) != trace['kv_sha256']:
            raise ValueError('K/V probe center differs from the original native trajectory')
        for name in LAYERS:
            slope, moment = shadow._probe(name, projected, mask)
            slopes[name] = slope
            moments.append(moment)
    values = torch.stack(moments).cpu()
    axes = [shadow.ops.kv[n][5] for n in LAYERS]
    branches = {}
    for branch, label in enumerate(('negative','positive')):
        branches[label] = {key: _slope_audit(values[[i for i,a in enumerate(axes) if a == axis],branch].sum(0).tolist())
                           for axis,key in enumerate(('K','V'))}
    audit = dict(physical_endpoint_calls=2*len(LAYERS), valid_tokens=mask.sum(1).tolist(),
                 center=shadow.center.tolist(), h=shadow.h, kv_sha256=trace['kv_sha256'],
                 moment_order=['ste_squared','physical_squared','ste_dot_physical','physical_zero_count','count'],
                 weighting='Each active token has weight 1/n_active within each CFG branch and prompt.',
                 layer_moments=dict(zip(LAYERS,values.tolist(),strict=True)), branches=branches)
    return projected, slopes, audit


def _repeat(current, archived):
    a, b = (np.asarray(v, dtype=np.float64) for v in (current, archived))
    if a.shape != b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Invalid matched STE repeat diagnostics')
    delta = a-b
    norm = np.linalg.norm(b)
    return dict(equal=bool(np.array_equal(a,b)), difference=delta.tolist(), max_abs=float(np.abs(delta).max()),
                relative_l2=float(np.linalg.norm(delta)/norm) if norm else None)


def same_graph_vjp(pipe, shadow, trace, dx, gains, archived=None):
    """Return the original (STE gradient, trajectory audit) plus same-backward physical contractions.

    Call under the existing fixed-down control, with neither ops.at nor shadow.at active.
    """
    ops = shadow.ops
    if (ops._active or torch.is_inference_mode_enabled() or not gains.is_leaf or not gains.requires_grad
            or gains.device != ops.device or gains.dtype != torch.float32 or not torch.equal(gains.detach(), shadow.center)
            or pipe.transformer is not shadow.transformer):
        raise ValueError('Expected the registered center leaf and inactive original native operators')
    projected, slopes, slope_audit = _physical_slopes(shadow, trace)
    nsteps = len(trace['steps'])
    seen = np.zeros((nsteps,len(LAYERS)),dtype=bool)
    terms = gains.new_empty(seen.shape, requires_grad=False)
    last_caption = last_version = None

    def verify(module, args):
        nonlocal last_caption, last_version
        actual, = args
        v = None if actual.is_inference() else actual._version
        if v is None or actual is not last_caption or v != last_version:
            if (actual.dtype != projected.dtype or actual.device != projected.device
                    or not torch.equal(actual, projected)):
                raise ValueError('Native K/V received different captions from its measured output slope')
            last_caption, last_version = actual, v

    # Keep the trainable shared gains and every actual _NativeFunction from the original replay.
    # The output hooks observe exactly the dY passed to those nodes; they return None.
    with ops.at(gains), layer_contributions(pipe,trace,gains,mode='ste') as original, ExitStack() as hooks:
        for i, name in enumerate(LAYERS):
            layer = ops.layers[name]
            hooks.enter_context(layer.register_forward_pre_hook(verify))

            def observe(module, args, y, index=i, slope=slopes[name]):
                if (not y.requires_grad or y.dtype != torch.bfloat16 or slope.shape != y.shape
                        or slope.device != y.device or slope.dtype != torch.float32):
                    raise ValueError('Original K/V output does not match its frozen physical slope')
                step = original.step
                if not 0 <= step < nsteps:
                    raise ValueError('K/V forward outside its original denoising step')

                def capture(dy):
                    if seen[step,index] or dy.shape != slope.shape or dy.dtype != torch.bfloat16:
                        raise ValueError('Duplicate or incompatible native output cotangent')
                    with torch.no_grad():
                        terms[step,index].copy_((dy.float()*slope).sum(dtype=torch.float32))
                    seen[step,index] = True

                hooks.callback(y.register_hook(capture).remove)

            hooks.enter_context(layer.register_forward_hook(observe))

        grad, trajectory = trajectory_vjp(pipe,trace,dx,gains)
        ste_layers = original.finish(trajectory)

    if not seen.all():
        raise ValueError(f'Only {int(seen.sum())}/{seen.size} native output cotangents observed')
    values = terms.cpu().double().numpy()
    if not np.isfinite(values).all():
        raise FloatingPointError('Nonfinite local physical contraction')
    axes = np.array([ops.kv[n][5] for n in LAYERS])
    per_step = np.stack([values[:,axes == a].sum(axis=1,dtype=np.float64) for a in range(2)],axis=-1)
    repeat = None
    if archived is not None:
        past = archived['trajectory_audit']
        if trajectory['kv_sha256'] != past['kv_sha256']:
            raise ValueError('Cannot compare STE repeats at different native weights')
        repeat = dict(full=_repeat(grad, archived['full']),
                      per_step_gains=_repeat(trajectory['per_step_gains'],past['per_step_gains']),
                      latent_cotangent_norms=_repeat([s['latent_cotangent_l2'] for s in trajectory['steps']],
                                                     [s['latent_cotangent_l2'] for s in past['steps']]))
    local = dict(mode='local',layers=list(LAYERS),timesteps=ste_layers['timesteps'], values=values.tolist(),
                 accumulation='FP32 dot per original dY, FP64 layer and step sums')
    return grad,trajectory,dict(local_gradient=per_step.sum(0).tolist(), local_per_step_gains=per_step.tolist(),
        local_layers=local, ste_layers=ste_layers, slope_audit=slope_audit, ste_repeat=repeat, output_cotangents=int(seen.sum()))
