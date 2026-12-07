"""Blend SANA's last two guided velocities at the final step of its 20-step sampler."""
import math

from diffusers import DPMSolverMultistepScheduler


def blend_velocity(current, previous, alpha):
    """Use the same multiply and add ordering for ordinary inference and prefix replay."""
    if alpha == 0:
        return current
    if previous is None or previous.shape != current.shape or previous.dtype != current.dtype or previous.device != current.device:
        raise ValueError("The terminal blend needs the preceding guided velocity on the same grid")
    return current + alpha * (previous - current)


class SanaTerminalBlendScheduler(DPMSolverMultistepScheduler):
    """Keep the first 19 updates and use a fitted velocity for the last flow update."""

    @classmethod
    def from_scheduler(cls, scheduler, alpha):
        if type(scheduler) is not DPMSolverMultistepScheduler:
            raise ValueError("Expected SANA's stock Diffusers scheduler")
        return cls.from_config(dict(scheduler.config, terminal_blend_alpha=alpha))

    @classmethod
    def from_config(cls, config, return_unused_kwargs=False, **kwargs):
        settings = dict(config)
        alpha = kwargs.pop("terminal_blend_alpha", settings.pop("terminal_blend_alpha", None))
        if alpha is None:
            raise ValueError("Supply a fitted terminal blend coefficient")
        alpha = float(alpha)
        if not math.isfinite(alpha) or not -0.5 <= alpha <= 1:
            raise ValueError("Expected a terminal blend coefficient in [-0.5, 1]")
        instance, unused = super().from_config(settings, return_unused_kwargs=True, **kwargs)
        cfg = instance.config
        if (cfg.algorithm_type != "dpmsolver++" or cfg.solver_type != "midpoint" or cfg.solver_order != 2
                or cfg.prediction_type != "flow_prediction" or cfg.final_sigmas_type != "zero" or cfg.thresholding
                or not cfg.use_flow_sigmas or cfg.flow_shift != 3 or cfg.use_dynamic_shifting
                or cfg.num_train_timesteps != 1000
                or any((cfg.use_karras_sigmas, cfg.use_lu_lambdas, cfg.use_exponential_sigmas, cfg.use_beta_sigmas))):
            raise ValueError("Expected the released SANA flow midpoint configuration")
        instance.register_to_config(terminal_blend_alpha=alpha)
        return (instance, unused) if return_unused_kwargs else instance

    def set_timesteps(self, num_inference_steps=None, device=None, **kwargs):
        if num_inference_steps != 20 or any(v is not None for v in kwargs.values()):
            raise ValueError("The terminal blend was fitted on SANA's original 20-step grid")
        super().set_timesteps(num_inference_steps=num_inference_steps, device=device, **kwargs)
        self._previous_velocity = None

    def step(self, model_output, timestep, sample, generator=None, variance_noise=None, return_dict=True):
        if self.num_inference_steps is None:
            raise ValueError("Initialize the 20-step grid before inference")
        if self.step_index is None:
            self._init_step_index(timestep)
        index = self.step_index
        alpha = self.config.terminal_blend_alpha
        if index == 19:
            model_output = blend_velocity(model_output, self._previous_velocity, alpha)
        result = super().step(model_output, timestep, sample, generator=generator,
                              variance_noise=variance_noise, return_dict=return_dict)
        if index == 18 and alpha != 0:
            self._previous_velocity = model_output.detach().clone()
        elif index == 19:
            self._previous_velocity = None
        return result
