"""Apply a fitted damping coefficient to SANA's DPM-Solver++ midpoint history term."""
import math

from diffusers import DPMSolverMultistepScheduler
import torch


class SanaDampedMidpointScheduler(DPMSolverMultistepScheduler):
    """Twenty-step flow scheduler using the original denoiser calls and sigma grid."""

    @classmethod
    def from_scheduler(cls, scheduler, damping):
        if type(scheduler) is not DPMSolverMultistepScheduler:
            raise ValueError("Expected the original Diffusers DPM-Solver scheduler")
        return cls.from_config(dict(scheduler.config, midpoint_damping=damping))

    @classmethod
    def from_config(cls, config, return_unused_kwargs=False, **kwargs):
        settings = dict(config)
        values = tuple(float(k) for k in settings.pop("midpoint_damping"))
        if (len(values) != 20 or not all(math.isfinite(k) and 0 <= k <= 1 for k in values)
                or values[0] != 1 or values[-1] != 1):
            raise ValueError("Expected 20 coefficients in [0, 1] with unchanged first-order endpoints")
        instance, unused = super().from_config(settings, return_unused_kwargs=True, **kwargs)
        cfg = instance.config
        if (cfg.algorithm_type != "dpmsolver++" or cfg.solver_order != 2
                or cfg.solver_type != "midpoint" or cfg.prediction_type != "flow_prediction"
                or not cfg.use_flow_sigmas or cfg.final_sigmas_type != "zero" or cfg.thresholding
                or cfg.flow_shift != 3.0 or cfg.num_train_timesteps != 1000 or cfg.use_dynamic_shifting
                or any((cfg.use_karras_sigmas, cfg.use_lu_lambdas, cfg.use_exponential_sigmas, cfg.use_beta_sigmas))):
            raise ValueError("Expected SANA's flow midpoint scheduler")
        instance.register_to_config(midpoint_damping=values)
        return (instance, unused) if return_unused_kwargs else instance

    @property
    def damping(self):
        return self.config.midpoint_damping

    def set_timesteps(self, num_inference_steps=None, device=None, **kwargs):
        if num_inference_steps != len(self.damping) or any(value is not None for value in kwargs.values()):
            raise ValueError("The damping coefficients were fitted to SANA's standard 20-step grid")
        return super().set_timesteps(num_inference_steps=num_inference_steps, device=device, **kwargs)

    def multistep_dpm_solver_second_order_update(self, model_output_list, *args, sample=None, noise=None, **kwargs):
        index = self.step_index
        k = self.damping[index]
        if k == 1:
            return super().multistep_dpm_solver_second_order_update(
                model_output_list, *args, sample=sample, noise=noise, **kwargs
            )
        if args or kwargs or noise is not None or sample is None:
            raise ValueError("Expected a deterministic midpoint step called by scheduler.step")
        previous, current = model_output_list
        # With flow sigmas alpha = 1 - sigma. All three sigmas are strictly
        # interior at a second-order step, except that the oldest may be one.
        levels = self.sigmas[index - 1:index + 2]
        sigma, next_sigma = levels[1:].unbind()
        logsnr = torch.log(1 - levels) - torch.log(levels)
        previous_h, h = logsnr.diff().unbind()
        scale = (1 - next_sigma) * (torch.exp(-h) - 1)
        first = (next_sigma / sigma) * sample - scale * current
        if k == 0:
            return first
        history = (-0.5 * scale) * ((1 / (previous_h / h)) * (current - previous))
        return first + k * history
