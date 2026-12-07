"""Passively record per-timestep, per-block contributions to PixArt's tied K/V FID gradients."""
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import numpy as np
import torch

from pixart_last_step_fit import read, sha_tensor
from pixart_terminal_gradient import digest, load_tensors, record
from pixart_text_kv_calibrate import LAYERS
from pixart_trajectory_panel import OUT as PARENT

OUT = PARENT.parent / 'trajectory_gain_layer_contributions_v1/original'


class LayerContributions:
    def __init__(self, trace, gains, mode):
        self.layers = tuple(LAYERS)
        self.timesteps = [int(step['t'].item()) for step in trace['steps']]
        self.mode = mode
        self.step = len(self.timesteps)
        self.values = gains.new_empty((len(self.timesteps), len(self.layers)), requires_grad=False)
        self.seen = np.zeros(self.values.shape, dtype=bool)

    def finish(self, audit):
        expected = np.asarray(audit['per_step_gains'] if isinstance(audit, dict) else audit, dtype=np.float64)
        if self.step != 0 or not self.seen.all() or expected.shape != (len(self.timesteps), 2):
            raise ValueError('Incomplete timestep or per-layer gradient coverage')
        values = self.values.cpu().double().numpy()
        if not np.isfinite(values).all() or not np.isfinite(expected).all():
            raise ValueError('Nonfinite layer contribution or parent gradient')
        residuals = []
        tolerances = []
        for axis, suffix in enumerate(('to_k', 'to_v')):
            selected = values[:, [n.endswith(suffix) for n in self.layers]]
            err = abs(selected.sum(1) - expected[:, axis])
            # FP32 additions in the autograd engine may be ordered differently from this FP64 sum.
            n = selected.shape[1]
            u = np.finfo(np.float32).eps/2
            bound = n*u/(1-n*u)*abs(selected).sum(1) + n*float(np.nextafter(np.float32(0), np.float32(1)))
            if np.any(err > bound):
                raise ValueError(f'Per-layer VJPs do not recover the original {suffix} gradient')
            residuals.append(float(err.max()))
            tolerances.append(float(bound.max()))
        return dict(mode=self.mode, layers=list(self.layers), timesteps=self.timesteps, values=values.tolist(),
                    max_abs_reconciliation=residuals, max_allowed_reconciliation=tolerances)


@contextmanager
def layer_contributions(pipe, trace, gains, mode):
    """Observe one existing trajectory_vjp call inside its gain binding; finish() after it returns."""
    from pixart_kv_local_secant import _GainSecant
    from pixart_native_vjp import _NativeFunction

    if (mode not in ('ste', 'local') or gains.shape != (2,) or not gains.requires_grad or not gains.is_leaf
            or gains.dtype != torch.float32 or len(trace['steps']) != 20):
        raise ValueError('Expected a native 20-step replay and a trainable FP32 [K,V] leaf')
    result = LayerContributions(trace, gains, mode)
    modules = [pipe.transformer.get_submodule(name) for name in result.layers]
    cores = {m.native: i for i, m in enumerate(modules)}
    axes = [int(n.endswith('to_v')) for n in result.layers]
    if len(cores) != len(modules):
        raise ValueError('Aliased K/V modules in contribution collector')
    active_layers = []

    def begin_step(module, args, kwargs):
        step = result.step - 1
        if step < 0 or not torch.equal(kwargs['timestep'].detach().cpu(), trace['steps'][step]['model_t']):
            raise ValueError('Transformer replay order differs from descending captured timesteps')
        result.step = step

    with ExitStack() as hooks:
        hooks.enter_context(pipe.transformer.register_forward_pre_hook(begin_step, with_kwargs=True))

        def attach(g, layer):
            step = result.step
            if (not 0 <= step < len(result.timesteps) or g.ndim != 0 or not g.requires_grad
                    or g._base is not gains or g.storage_offset() != gains.storage_offset() + gains.stride(0)*axes[layer]):
                raise ValueError('Observed scalar does not trace to the expected gain/step')
            def collect(dg):
                if result.seen[step, layer] or dg.dtype != torch.float32 or dg.shape != ():
                    raise ValueError('Duplicate or non-scalar gain contribution')
                result.values[step, layer].copy_(dg.detach())
                result.seen[step, layer] = True
                # Tensor hooks returning None preserve the native gain gradient.
            hooks.callback(g.register_hook(collect).remove)

        if mode == 'ste':
            original_apply = _NativeFunction.apply

            def apply(x, gain, weight, direction, normal, core, lut):
                if gain is not None:
                    if core not in cores:
                        raise ValueError('A non-K/V module received a native gain')
                    attach(gain, cores[core])
                return original_apply(x, gain, weight, direction, normal, core, lut)

            hooks.enter_context(patch.object(_NativeFunction, 'apply', staticmethod(apply)))
        else:
            for i, module in enumerate(modules):
                def entering(module, args, index=i):
                    active_layers.append(index)

                def leaving(module, args, output):
                    active_layers.pop()

                hooks.enter_context(module.register_forward_pre_hook(entering))
                hooks.enter_context(module.register_forward_hook(leaving, always_call=True))
            original_apply = _GainSecant.apply

            def apply(actual, gain, slope):
                if len(active_layers) != 1:
                    raise ValueError('Local gain application is outside its native K/V module')
                attach(gain, active_layers[-1])
                return original_apply(actual, gain, slope)

            hooks.enter_context(patch.object(_GainSecant, 'apply', staticmethod(apply)))
        yield result


@contextmanager
def observe_original_fit():
    """Wrap the frozen original VJP and pair its trace with the exact archived image-side seeds."""
    import pixart_cache_center_vjp as cache
    import pixart_trajectory_metric as metric
    import pixart_trajectory_vjp as replay

    image_side = metric.latent_cotangent
    trajectory = replay.trajectory_vjp
    pending = None

    @wraps(image_side)
    def remember(pipe, gpu_evaluator, cpu_evaluator, final_latent, png_path, expected_feature, cotangent):
        nonlocal pending
        if pending is not None:
            raise ValueError('An image seed did not reach its original trajectory')
        answer = image_side(pipe, gpu_evaluator, cpu_evaluator, final_latent, png_path, expected_feature, cotangent)
        pending = (Path(png_path).stem, final_latent, answer[0])
        return answer

    @wraps(trajectory)
    def observed(pipe, trace, dx, gains):
        nonlocal pending
        if pending is None or pending[1] is not trace['x0'] or pending[2] is not dx:
            raise ValueError('Unmatched original image seed and trajectory')
        stem = pending[0]
        pending = None
        image_archive = cache.CACHE/(stem+'.pt')
        data = load_tensors(image_archive)
        source = read(PARENT/'fit/rows'/(stem+'.json'))
        if (any(source[k] != data['source'][k] for k in source)
                or data['dx_sha256'] != sha_tensor(dx) or data['latent'] != sha_tensor(trace['x0'])):
            raise ValueError('Image cotangent and parent trace receipts differ')
        with layer_contributions(pipe, trace, gains, mode='ste') as monitor:
            answer = trajectory(pipe, trace, dx, gains)
        row = monitor.finish(answer[1])
        record(OUT/(stem+'.json'), dict(**row, source=source, image_archive=digest(image_archive),
               dx=data['dx_sha256'], feature=data['feature'], cotangent=data['cotangent'],
               parent_implementation=data['source']['parent_implementation'],
               observer=digest(Path(__file__))), immutable=True)
        return answer

    with patch.object(metric,'latent_cotangent',remember), patch.object(replay,'trajectory_vjp',observed):
        yield


if __name__ == '__main__':
    if sys.argv[1:] != ['fit']:
        raise SystemExit('usage: pixart_gain_layer_contributions.py fit')
    with observe_original_fit():
        runpy.run_module('pixart_cache_center_vjp', run_name='__main__')
