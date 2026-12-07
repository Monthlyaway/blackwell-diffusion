"""Ordinary SANA deployment and quality-only tracing of a frozen terminal gain per channel."""
from contextlib import ExitStack
from functools import wraps
from hashlib import sha256
import json
from numbers import Real
import struct
from unittest.mock import patch

from diffusers import DPMSolverMultistepScheduler
import torch

from blackwell_quant.research.sana_terminal_channel import SanaTerminalChannelScheduler
import sana_cfg_image_fid as cfg
from sana_midpoint_image_deploy import Deployment as SchedulerDeployment


CONFIG = 'artifacts/models/sana/scheduler/scheduler_config.json'


def _gains(values):
    cfg.require(isinstance(values, (tuple, list)) and len(values) == 32
                and all(isinstance(v, Real) and not isinstance(v, bool) and -.5 <= v <= .5 for v in values),
                'Expected 32 finite fitted channel gains in [-0.5, 0.5]')
    return tuple(float(v) if v else 0. for v in values)


def _gain_sha(values):
    return sha256(struct.pack('<32f', *values)).hexdigest()


def expected_trace(spec, role):
    backend, values = role
    cfg.require(backend in ('native','bf16'), 'Unknown SANA backend')
    gains = _gains(values)
    times = list(spec['timesteps'])
    sigmas = list(spec['sigmas'])
    cfg.require(len(times) == 20 and len(sigmas) == 21 and sigmas[-1] == 0
                and spec['settings'] == dict(resolution=1024, steps=20, guidance=4.5, batch_size=1),
                'Unexpected SANA deployment grid or ordinary settings')
    return dict(backend=backend, gains=list(gains), gains_sha256=_gain_sha(gains),
                transformer_sha256=spec['stock_transformer'] if backend == 'native' else spec['bf16_transformer']['weights_sha256'],
                scheduler=(SanaTerminalChannelScheduler if any(gains) else DPMSolverMultistepScheduler).__name__,
                scheduler_config_sha256=spec['bf16_and_shared_assets'][CONFIG],
                guidance_scale=4.5, timesteps=times, sigmas=sigmas, denoiser_timesteps=[[t,t] for t in times],
                solver_timesteps=times, solver_orders=[1]+[2]*18+[1], denoiser_dtype='bfloat16',
                guided_dtype='float32', sample_dtype='float32', unmodified_guided_calls=19 if any(gains) else 20,
                terminal_velocity='current + gains*(previous-current)' if any(gains) else 'current')


def _config(solver):
    # Diffusers serialization metadata varies across loaders. Compare every constructor setting.
    return {k:v for k,v in solver.config.items() if not k.startswith('_')}


class Deployment(SchedulerDeployment):
    def __init__(self, roles, spec, *, pipes=None):
        cfg.require(roles, 'Expected at least one frozen SANA role')
        self.expected = {arm:expected_trace(spec, role) for arm,role in roles.items()}
        self.roles = {arm:(backend, _gains(gains)) for arm,(backend,gains) in roles.items()}
        config_bytes = (cfg.ROOT/CONFIG).read_bytes()
        cfg.require(sha256(config_bytes).hexdigest() == spec['bf16_and_shared_assets'][CONFIG],
                    'Different registered scheduler configuration')
        stock_config = _config(DPMSolverMultistepScheduler.from_config(json.loads(config_bytes)))
        self.pipes = cfg.Deployment(dict(spec, schedules={}), self.roles, pipes=pipes).pipes
        self.original = {b:p.scheduler for b,p in self.pipes.items()}
        self.transformers = {b:p.transformer for b,p in self.pipes.items()}
        self.solvers, self.configs = {}, {}
        for arm, (backend, gains) in self.roles.items():
            base = self.original[backend]
            cfg.require(type(base) is DPMSolverMultistepScheduler and _config(base) == stock_config
                        and self.transformers[backend].config.timestep_scale == 1.,
                        'Unexpected resident SANA scheduler configuration or time scale')
            solver = SanaTerminalChannelScheduler.from_scheduler(base, gains) if any(gains) else base
            expected_config = (dict(stock_config, terminal_channel_gains=gains, terminal_blend_alpha=0.)
                               if any(gains) else stock_config)
            cfg.require(_config(solver) == expected_config, 'Channel scheduler changed stock configuration')
            self.solvers[arm], self.configs[arm] = solver, expected_config
        self.active, self.trace, self.observing = None, None, True

    def image(self, arm, row):
        cfg.require(self.active == arm, 'Wrong active terminal channel role')
        backend, gains = self.roles[arm]
        pipe, solver = self.pipes[backend], self.solvers[arm]
        cfg.require(pipe.transformer is self.transformers[backend] and pipe.scheduler is solver,
                    'Changed active SANA transformer or scheduler')
        self.trace = None
        if not self.observing:
            return cfg.study.generate_one(self, 'sana', row, 1024, 20)

        cfg.require(_config(solver) == self.configs[arm], 'Changed active scheduler configuration or gains')
        times, steps, orders = [], [], []
        current = previous = guided = None
        conversions = unchanged = 0
        step, convert = solver.step, solver.convert_model_output

        def denoise(module, args, kwargs, output):
            nonlocal guided
            cfg.require(module is pipe.transformer and len(times) == len(steps)
                        and args[0].shape == (2,32,32,32) and args[0].dtype == torch.bfloat16
                        and kwargs['timestep'].shape == (2,) and output[0].shape == args[0].shape
                        and output[0].dtype == torch.bfloat16, 'Unexpected denoiser precision, shape or call order')
            times.append(kwargs['timestep'].detach())
            u, c = output[0].detach().float().chunk(2)
            guided = u + 4.5*(c-u)

        @wraps(step)
        def observe_step(model_output, timestep, sample, *args, **kwargs):
            nonlocal current, previous
            i = len(steps)
            cfg.require(len(times) == i+1 and guided is not None and 0 <= i < 20 and
                        sample.shape == model_output.shape == (1,32,32,32) and
                        sample.dtype == model_output.dtype == torch.float32 and torch.equal(model_output, guided),
                        'Wrong ordinary FP32 sample, guided velocity or denoiser count')
            current = model_output
            if i == 18:
                previous = model_output.detach().clone()
            steps.append(timestep.detach())
            return step(model_output, timestep, sample, *args, **kwargs)

        @wraps(convert)
        def observe_convert(model_output, *args, **kwargs):
            nonlocal conversions, unchanged, guided
            cfg.require(solver.step_index == conversions == len(steps)-1, 'Wrong solver conversion order')
            if conversions == 19 and any(gains):
                expected = guided + guided.new_tensor(gains).view(1,32,1,1)*(previous-guided)
                cfg.require(torch.equal(model_output.view(torch.int32), expected.view(torch.int32)),
                            'Different elementwise terminal velocity')
            else:
                cfg.require(model_output is current, 'Replaced a stock or prefix velocity')
                cfg.require(torch.equal(model_output.view(torch.int32), guided.view(torch.int32)),
                            'Modified a stock or prefix velocity in place')
                unchanged += 1
            conversions += 1
            guided = None
            return convert(model_output, *args, **kwargs)

        def order_hook(method, number):
            @wraps(method)
            def observe(*args, **kwargs):
                cfg.require(solver.step_index == len(orders) == len(steps)-1, 'Wrong solver update order')
                orders.append(number)
                return method(*args, **kwargs)
            return observe

        with ExitStack() as observers:
            observers.enter_context(pipe.transformer.register_forward_hook(denoise, with_kwargs=True))
            observers.enter_context(patch.object(solver, 'step', observe_step))
            observers.enter_context(patch.object(solver, 'convert_model_output', observe_convert))
            for name, number in (('dpm_solver_first_order_update',1), ('multistep_dpm_solver_second_order_update',2)):
                observers.enter_context(patch.object(solver, name, order_hook(getattr(solver, name), number)))
            image = cfg.study.generate_one(self, 'sana', row, 1024, 20)
        cfg.require(len(times) == len(steps) == len(orders) == conversions == solver.step_index == 20,
                    'Incomplete ordinary SANA trace')
        applied = tuple(getattr(solver.config, 'terminal_channel_gains', (0.,)*32))
        observed = dict(self.expected[arm], gains=list(applied), gains_sha256=_gain_sha(applied),
                        scheduler=type(solver).__name__, guidance_scale=self.guidance,
                        timesteps=solver.timesteps.tolist(), sigmas=solver.sigmas.tolist(),
                        denoiser_timesteps=torch.stack(times).tolist(), solver_timesteps=torch.stack(steps).tolist(),
                        solver_orders=orders, unmodified_guided_calls=unchanged)
        cfg.require(observed == self.expected[arm], 'Different registered gain identity, grid or solver order')
        self.trace = observed
        return image
