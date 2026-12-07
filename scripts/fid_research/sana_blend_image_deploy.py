"""Run and observe an ordinary SANA terminal velocity blend at either precision."""
from contextlib import ExitStack
from functools import wraps
from unittest.mock import patch

from diffusers import DPMSolverMultistepScheduler
import torch

from blackwell_quant.research.sana_terminal_blend import SanaTerminalBlendScheduler
import sana_cfg_image_fid as cfg
from sana_midpoint_image_deploy import Deployment as SchedulerDeployment


def expected_trace(spec, role):
    backend, alpha = role
    cfg.require(backend in ('native','bf16') and alpha in spec['alphas'].values(), 'Unknown terminal blend')
    return dict(backend=backend, alpha=alpha, transformer_sha256=spec['stock_transformer'] if backend=='native'
                else spec['bf16_transformer']['weights_sha256'], guidance_scale=4.5,
                scheduler=(DPMSolverMultistepScheduler if alpha==0 else SanaTerminalBlendScheduler).__name__,
                timesteps=spec['timesteps'], sigmas=spec['sigmas'],
                denoiser_timesteps=[[t,t] for t in spec['timesteps']], solver_timesteps=spec['timesteps'],
                unmodified_guided_calls=20 if alpha==0 else 19,
                terminal_velocity='current' if alpha==0 else 'current + alpha*(previous-current)')


class Deployment(SchedulerDeployment):
    """Use the existing precision-checked pipeline loader and scheduler switch for both arms."""

    def __init__(self, roles, spec, *, pipes=None):
        self.roles = roles
        self.pipes = cfg.Deployment(dict(spec, schedules={}), roles, pipes=pipes).pipes
        self.original = {b:p.scheduler for b,p in self.pipes.items()}
        self.transformers = {b:p.transformer for b,p in self.pipes.items()}
        self.expected = {a:expected_trace(spec,role) for a,role in roles.items()}
        self.solvers = {}
        for a,(backend,alpha) in roles.items():
            scheduler = self.original[backend]
            cfg.require(type(scheduler) is DPMSolverMultistepScheduler, 'Expected the original SANA scheduler')
            self.solvers[a] = scheduler if alpha==0 else SanaTerminalBlendScheduler.from_scheduler(scheduler,alpha)
        self.active, self.trace, self.observing = None,None,True

    def image(self, arm, row):
        cfg.require(self.active==arm, 'Wrong active terminal blend')
        backend, alpha = self.roles[arm]
        pipe, scheduler = self.pipes[backend], self.solvers[arm]
        cfg.require(pipe.transformer is self.transformers[backend] and pipe.scheduler is scheduler,
                    'Active transformer or scheduler changed')
        self.trace = None
        if not self.observing:
            return cfg.study.generate_one(self, 'sana', row, 1024, 20)
        denoiser, steps = [], []
        current = previous = None
        conversions = 0
        step, convert = scheduler.step, scheduler.convert_model_output

        def before(module, args, kwargs):
            cfg.require(module is self.transformers[backend] and args[0].shape==(2,32,32,32)
                        and args[0].dtype==torch.bfloat16 and kwargs['timestep'].shape==(2,),
                        'Unexpected two-branch guided denoiser')
            denoiser.append(kwargs['timestep'].detach())

        @wraps(step)
        def observed_step(model_output, timestep, sample, *args, **kwargs):
            nonlocal current, previous
            cfg.require(model_output.dtype==torch.float32 and model_output.shape==(1,32,32,32),
                        'Expected a guided FP32 velocity')
            steps.append(timestep.detach())
            current = model_output
            if len(steps)==19:
                previous = current.detach().clone()
            return step(model_output,timestep,sample,*args,**kwargs)

        @wraps(convert)
        def observed_convert(model_output, *args, **kwargs):
            nonlocal conversions
            cfg.require(conversions==len(steps)-1 and scheduler.step_index==conversions, 'Wrong solver call order')
            if conversions==19 and alpha!=0:
                cfg.require(torch.equal(model_output,current+alpha*(previous-current)), 'Unexpected applied terminal velocity')
            else:
                cfg.require(model_output is current, 'Modified a stock or pre-terminal velocity')
            conversions += 1
            return convert(model_output,*args,**kwargs)

        with ExitStack() as evidence:
            evidence.enter_context(pipe.transformer.register_forward_pre_hook(before,with_kwargs=True))
            evidence.enter_context(patch.object(scheduler,'step',observed_step))
            evidence.enter_context(patch.object(scheduler,'convert_model_output',observed_convert))
            image = cfg.study.generate_one(self, 'sana', row, 1024, 20)
        cfg.require(len(denoiser)==len(steps)==conversions==20, 'Incomplete production trajectory')
        observed = dict(self.expected[arm], scheduler=type(scheduler).__name__, guidance_scale=self.guidance,
                        alpha=getattr(scheduler.config,'terminal_blend_alpha',0.),
                        timesteps=scheduler.timesteps.tolist(), sigmas=scheduler.sigmas.tolist(),
                        denoiser_timesteps=torch.stack(denoiser).tolist(), solver_timesteps=torch.stack(steps).tolist())
        cfg.require(observed==self.expected[arm], 'The deployed scheduler or grid differs from the registration')
        self.trace = observed
        return image
