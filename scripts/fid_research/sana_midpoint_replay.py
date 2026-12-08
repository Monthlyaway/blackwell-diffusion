"""Replay the public SANA CFG trajectories and isolate the actual midpoint history term."""

import numpy as np
import torch
from diffusers import DPMSolverMultistepScheduler

import sana_terminal_image_response as terminal

BRANCHES = ("native", "native_repeat", "teacher")
SCHEDULER = terminal.SCHEDULER


def scheduler():
    s = DPMSolverMultistepScheduler.from_pretrained(SCHEDULER, local_files_only=True)
    s.set_timesteps(20, device="cpu")
    if (s.config.solver_type, s.config.solver_order, s.config.algorithm_type, s.config.prediction_type,
            s.config.use_flow_sigmas, s.config.final_sigmas_type, s.config.thresholding) != (
                "midpoint", 2, "dpmsolver++", "flow_prediction", True, "zero", False):
        raise ValueError("Expected the public flow-prediction SANA midpoint scheduler")
    if s.sigmas[-1] != 0 or not torch.all(s.sigmas[:-1] > s.sigmas[1:]):
        raise ValueError("Invalid descending noise levels")
    return s


def coefficients(sigmas, i):
    """Current and next noise fractions. Both endpoints take a first-order step."""
    current, target = sigmas[i:i+2]
    ratio = target / current
    logsnr = torch.log(1 - sigmas) - torch.log(sigmas)
    h = logsnr[i + 1] - logsnr[i]
    data_coefficient = (1 - target) * (torch.exp(-h) - 1.0)
    inverse_r = None
    if 0 < i < len(sigmas) - 2:
        previous_h = logsnr[i] - logsnr[i - 1]
        inverse_r = 1.0 / (previous_h / h)
    return ratio, data_coefficient, inverse_r


def first_and_history(sample, previous, current, coefficients_at_step):
    """Return FP32 first-order next state and additive FP32 second-order contribution."""
    ratio, data_coefficient, inverse_r = coefficients_at_step
    first = ratio * sample - data_coefficient * current
    if inverse_r is None:
        return first, torch.zeros_like(first)
    derivative = inverse_r * (current - previous)
    return first, (-0.5 * data_coefficient) * derivative


def tokens(tensor):
    return tensor.flatten(2).transpose(1, 2).squeeze(0).double().numpy()


def replay(data, seed, terminal_receipt, schedules=None):
    """Yield normalized first-order increments and additive history, at shared original states."""
    solvers = {name: scheduler() for name in BRANCHES}
    s = solvers["native"]
    if not torch.equal(data["timestep"][:, 0].long(), s.timesteps):
        raise ValueError("Recorded timetable differs")
    sample = torch.randn((1, *data["latent"].shape[1:]), generator=torch.Generator().manual_seed(seed))
    for i, timestep in enumerate(s.timesteps):
        observed = data["latent"][i]
        rounded = sample[0].bfloat16()
        mismatch = float((rounded != observed).float().mean())
        relative = float((rounded.float() - observed.float()).norm() / observed.float().norm())
        prior = terminal_receipt["prefix"]["steps"][i]
        if (mismatch > .01 or relative > .0003 or mismatch != prior["unequal_fraction"]
                or abs(relative - prior["relative_l2"]) > 1e-8):
            raise ValueError(f"Stock prefix mismatch at call {i+1}")
        delta = float(s.sigmas[i + 1] - s.sigmas[i])
        c = coefficients(s.sigmas, i)
        updates, fields, oracle, deployed = {}, {}, {}, {}
        for name in BRANCHES:
            solver = solvers[name]
            velocity = terminal.guided(data[name][i], 4.5).unsqueeze(0)
            x0 = sample - s.sigmas[i] * velocity
            first, history = first_and_history(sample, solver.model_outputs[-1], x0, c)
            if solver.step_index is None:
                solver._init_step_index(timestep)
            original_first = solver.dpm_solver_first_order_update(x0, sample=sample)
            target = solver.step(velocity, timestep, sample, return_dict=False)[0]
            if not torch.equal(first, original_first) or not torch.equal(first + history, target):
                raise ValueError(f"Midpoint endpoint mismatch for {name} at call {i+1}")
            normalized_first = (tokens(first) - tokens(sample)) / delta
            normalized_history = tokens(history) / delta
            normalized_exact = (tokens(target) - tokens(sample)) / delta
            affine_error = np.max(np.abs(normalized_first + normalized_history - normalized_exact))
            if affine_error > 5e-5:
                raise ValueError(f"Excess FP32 addition roundoff {affine_error}")
            if i == len(s.timesteps) - 1:
                key = {"native": "stock", "native_repeat": "repeat", "teacher": "teacher"}[name]
                if terminal.tensor_sha(target[0]) != terminal_receipt["latent"][key]:
                    raise ValueError(f"Original terminal replay mismatch for {name}")
            if schedules and name != "teacher":
                deployed[name] = {}
                for policy, weights in schedules.items():
                    k = weights[i]
                    next_state = first + k * history
                    deployed[name][policy] = (tokens(next_state) - tokens(sample)) / delta
            fields[name] = (normalized_first, normalized_history, normalized_exact)
            oracle[name] = float(affine_error)
            updates[name] = target
        yield fields, deployed, dict(unequal_fraction=mismatch, relative_l2=relative,
                           normalized_max_fp32_roundoff=oracle)
        sample = updates["native"]
