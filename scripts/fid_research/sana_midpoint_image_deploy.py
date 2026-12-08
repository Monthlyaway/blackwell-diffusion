"""Observe the production SANA denoiser and DPM-Solver calls for the midpoint image study."""
from contextlib import ExitStack, contextmanager
from functools import wraps
from unittest.mock import patch

from diffusers import DPMSolverMultistepScheduler
import torch

from blackwell_quant.research.sana_midpoint import SanaDampedMidpointScheduler
import sana_cfg_image_fid as cfg


def expected_trace(spec, role):
    backend, name = role
    cfg.require(backend in ('native', 'bf16') and name in ('stock', 'fd', 'mse'), 'Unknown midpoint role')
    times = spec['timesteps']
    return dict(backend=backend, schedule=name,
                transformer_sha256=spec['stock_transformer'] if backend == 'native' else spec['bf16_transformer']['weights_sha256'],
                solver=DPMSolverMultistepScheduler.__name__ if name == 'stock' else SanaDampedMidpointScheduler.__name__,
                guidance_scale=4.5, timesteps=list(times), sigmas=list(spec['sigmas']),
                denoiser_timesteps=[[t, t] for t in times], step_timesteps=list(times),
                first_order_indices=[0, 19], history_indices=list(range(1, 19)),
                history_coefficients=list(spec['schedules'][name][1:-1]))


class Deployment:
    def __init__(self, roles, schedules, spec, *, pipes=None):
        cfg.require(roles and schedules == spec['schedules'] and schedules['stock'] == [1.] * 20,
                    'Different registered midpoint schedules')
        # Reuse the released native/BF16 loading path and its physical head and precision checks.
        self.pipes = cfg.Deployment(spec, roles, pipes=pipes).pipes
        self.roles = roles
        self.original = {b: p.scheduler for b, p in self.pipes.items()}
        self.transformers = {b: p.transformer for b, p in self.pipes.items()}
        self.solvers = {}
        self.expected = {}
        for arm, (backend, name) in roles.items():
            self.expected[arm] = expected_trace(spec, (backend, name))
            base = self.original[backend]
            cfg.require(type(base) is DPMSolverMultistepScheduler and
                        self.transformers[backend].config.timestep_scale == 1., 'Unexpected stock SANA solver or time scale')
            self.solvers[arm] = (base if name == 'stock'
                                 else SanaDampedMidpointScheduler.from_scheduler(base, schedules[name]))
        self.active = None
        self.observing = True
        self.trace = None

    def activate(self, arm):
        backend, _ = self.roles[arm]
        pipe = self.pipes[backend]
        cfg.require(pipe.transformer is self.transformers[backend], 'Changed resident SANA transformer')
        # Switching for inference only avoids changing DiffusionPipeline's serialized component registry.
        object.__setattr__(pipe, 'scheduler', self.solvers[arm])
        self.active = arm

    def __call__(self, **kwargs):
        cfg.require(kwargs['guidance_scale'] == 4.5 and kwargs['num_inference_steps'] == 20 and
                    kwargs['use_resolution_binning'] is False and kwargs['height'] == kwargs['width'] == 1024,
                    'Unexpected SANA image settings')
        self.guidance = kwargs['guidance_scale']
        return self.pipes[self.roles[self.active][0]](**kwargs)

    def image(self, arm, row):
        cfg.require(self.active == arm, 'Wrong active midpoint arm')
        backend, name = self.roles[arm]
        pipe, scheduler = self.pipes[backend], self.solvers[arm]
        cfg.require(pipe.transformer is self.transformers[backend] and pipe.scheduler is scheduler,
                    'Changed active transformer or scheduler')
        self.trace = None
        if not self.observing:
            return cfg.study.generate_one(self, 'sana', row, 1024, 20)

        denoiser, steps, first, history, coefficients = [], [], [], [], []

        def before(module, args, kwargs):
            cfg.require(module is pipe.transformer and args[0].shape == (2, 32, 32, 32)
                        and args[0].dtype == torch.bfloat16 and kwargs['timestep'].shape == (2,),
                        'Changed denoiser, precision or classifier-free branch shape')
            denoiser.append(kwargs['timestep'].detach())

        step = scheduler.step
        first_update = scheduler.dpm_solver_first_order_update
        second_update = scheduler.multistep_dpm_solver_second_order_update

        @wraps(step)
        def observe_step(model_output, timestep, sample, *args, **kwargs):
            steps.append(timestep.detach())
            return step(model_output, timestep, sample, *args, **kwargs)

        @wraps(first_update)
        def observe_first(*args, **kwargs):
            first.append(scheduler.step_index)
            return first_update(*args, **kwargs)

        @wraps(second_update)
        def observe_second(*args, **kwargs):
            index = scheduler.step_index
            history.append(index)
            coefficients.append(1. if name == 'stock' else scheduler.damping[index])
            return second_update(*args, **kwargs)

        with ExitStack() as stack:
            stack.enter_context(pipe.transformer.register_forward_pre_hook(before, with_kwargs=True))
            stack.enter_context(patch.object(scheduler, 'step', observe_step))
            stack.enter_context(patch.object(scheduler, 'dpm_solver_first_order_update', observe_first))
            stack.enter_context(patch.object(scheduler, 'multistep_dpm_solver_second_order_update', observe_second))
            result = cfg.study.generate_one(self, 'sana', row, 1024, 20)
        cfg.require(len(denoiser) == len(steps) == 20, 'Missing or extra production denoiser/solver call')
        expected = self.expected[arm]
        observed = dict(backend=backend, schedule=name, transformer_sha256=expected['transformer_sha256'],
                        solver=type(scheduler).__name__, guidance_scale=self.guidance,
                        timesteps=scheduler.timesteps.tolist(), sigmas=scheduler.sigmas.tolist(),
                        denoiser_timesteps=torch.stack(denoiser).tolist(), step_timesteps=torch.stack(steps).tolist(),
                        first_order_indices=first, history_indices=history, history_coefficients=coefficients)
        cfg.require(observed == expected, 'Production timestep grid, solver order or damping differs from fit')
        self.trace = observed
        return result

    @contextmanager
    def timing(self):
        """Time the same resident deployment after removing the quality observers."""
        old = self.observing
        self.observing = False
        try:
            yield self
        finally:
            self.observing = old

    def restore(self):
        for backend, pipe in self.pipes.items():
            object.__setattr__(pipe, 'scheduler', self.original[backend])
            cfg.require(pipe.transformer is self.transformers[backend] and pipe.scheduler is self.original[backend],
                        'Failed to restore original SANA deployment')
        self.active = None
        self.trace = None
