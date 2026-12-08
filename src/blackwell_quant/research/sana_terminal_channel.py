"""Deploy the per-channel final velocity update fitted on SANA's native 20-step trajectories."""
from numbers import Real

import torch
from diffusers import DPMSolverMultistepScheduler

from .sana_terminal_blend import SanaTerminalBlendScheduler


class SanaTerminalChannelScheduler(SanaTerminalBlendScheduler):
    """Keep the stock prefix and apply one fitted gain per guided latent channel at step 20."""

    @classmethod
    def from_scheduler(cls, scheduler, gains):
        if type(scheduler) is not DPMSolverMultistepScheduler:
            raise ValueError("Expected SANA's stock Diffusers scheduler")
        return cls.from_config(scheduler.config, terminal_channel_gains=gains)

    @classmethod
    def from_config(cls, config, return_unused_kwargs=False, **kwargs):
        settings = dict(config)
        gains = kwargs.pop("terminal_channel_gains", settings.pop("terminal_channel_gains", None))
        if isinstance(gains, torch.Tensor):
            gains = gains.detach().cpu().tolist()
        try:
            values = tuple(gains)
        except TypeError as exc:
            raise ValueError("Expected 32 finite terminal channel gains") from exc
        if len(values) != 32 or any(isinstance(x, bool) or not isinstance(x, Real) for x in values):
            raise ValueError("Expected one real terminal gain per SANA latent channel")
        if not all(-.5 <= x <= .5 for x in values):
            raise ValueError("Terminal channel gains must lie in the fitted interval [-0.5, 0.5]")
        # The scalar class checks the released solver configuration and owns the grid reset.
        alpha = kwargs.pop("terminal_blend_alpha", settings.pop("terminal_blend_alpha", 0.))
        if alpha != 0:
            raise ValueError("The fitted channel gains already specify the complete terminal blend")
        solver, unused = super().from_config(settings, return_unused_kwargs=True, terminal_blend_alpha=0., **kwargs)
        solver.register_to_config(terminal_channel_gains=tuple(float(x) for x in values))
        solver._active_channels = any(solver.config.terminal_channel_gains)
        solver._gain_tensor = None
        return (solver, unused) if return_unused_kwargs else solver

    def step(self, model_output, timestep, sample, generator=None, variance_noise=None, return_dict=True):
        if self.num_inference_steps is None:
            raise ValueError("Initialize the 20-step grid before inference")
        if self.step_index is None:
            self._init_step_index(timestep)
        index = self.step_index
        if self._active_channels and index == 19:
            previous = self._previous_velocity
            if (previous is None or previous.shape != model_output.shape or previous.device != model_output.device
                    or previous.dtype != model_output.dtype or model_output.ndim != 4 or model_output.shape[1] != 32):
                raise ValueError("Expected the preceding guided velocity on the same 32-channel latent grid")
            gains = self._gain_tensor
            if gains is None or gains.device != model_output.device or gains.dtype != model_output.dtype:
                self._gain_tensor = gains = model_output.new_tensor(self.config.terminal_channel_gains).view(1, 32, 1, 1)
            model_output = model_output + gains * (previous - model_output)
        result = DPMSolverMultistepScheduler.step(self, model_output, timestep, sample, generator=generator,
                                                 variance_noise=variance_noise, return_dict=return_dict)
        if self._active_channels and index == 18:
            self._previous_velocity = model_output.detach().clone()
        elif index == 19:
            self._previous_velocity = None
        return result
