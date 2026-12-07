"""Generate five SANA terminal-policy images from one measured native trajectory."""
from contextlib import ExitStack
from copy import copy
from functools import wraps
from hashlib import sha256
from unittest.mock import patch

from diffusers import DPMSolverMultistepScheduler
import torch

from blackwell_quant.research.sana_terminal_blend import SanaTerminalBlendScheduler, blend_velocity
from blackwell_quant.runtime import generate_one
from sana_public_nvfp4_eval import require


def tensor_hash(tensor):
    return sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def fork_last_step(scheduler, current, previous, timestep, sample, alpha):
    """Fork only the mutable fields written by the registered first-order final step."""
    require(type(scheduler) is DPMSolverMultistepScheduler and scheduler.step_index == 19
            and len(scheduler.timesteps) == 20 and scheduler.config.algorithm_type == 'dpmsolver++'
            and scheduler.config.prediction_type == 'flow_prediction' and scheduler.config.final_sigmas_type == 'zero',
            'Expected the last first-order stock SANA flow step')
    fork = copy(scheduler)
    fork.model_outputs = list(scheduler.model_outputs)
    flow = blend_velocity(current, previous, alpha)
    # The live instance has a passive step observer. Call the original class method
    # on the copied state so the observer cannot update the live step twice.
    return DPMSolverMultistepScheduler.step(fork, flow, timestep, sample, return_dict=False)[0]


def decode(pipe, latent):
    latent = latent.to(pipe.vae.dtype) / pipe.vae.config.scaling_factor
    decoded = pipe.vae.decode(latent, return_dict=False)[0]
    return pipe.image_processor.postprocess(decoded, output_type='pil')[0]


@torch.inference_mode()
def render_row(pipe, row, keys, weights, spec, *, check_deployment=False):
    scheduler = pipe.scheduler
    require(type(scheduler) is DPMSolverMultistepScheduler and list(weights.values()).count(0.) == 1
            and set(keys) == set(weights) and len(keys) == len(weights), 'Different native solver or candidates')
    zero = next(k for k in keys if weights[k] == 0.)
    step = scheduler.step
    first, second = scheduler.dpm_solver_first_order_update, scheduler.multistep_dpm_solver_second_order_update
    current_inputs, terminal, latents, steps, denoiser, orders = {}, {}, {}, [], [], []
    # Smoke only. Feed the actual captured native outputs through the deployment
    # implementation's full history, so every candidate sees the identical prefix.
    solvers, states = {}, {}

    def before(module, args, kwargs):
        require(module is pipe.transformer and args[0].shape == (2,32,32,32) and args[0].dtype == torch.bfloat16,
                'Unexpected native CFG call shape or precision')
        denoiser.append(kwargs['timestep'].detach())

    @wraps(first)
    def observe_first(*args, **kwargs):
        orders.append(1)
        return first(*args, **kwargs)

    @wraps(second)
    def observe_second(*args, **kwargs):
        orders.append(2)
        return second(*args, **kwargs)

    @wraps(step)
    def observe_step(model_output, timestep, sample, *args, **kwargs):
        i = len(steps)
        require(model_output.dtype == sample.dtype == torch.float32 and model_output.shape == sample.shape == (1,32,32,32)
                and (i==0 or scheduler.step_index == i), 'Different native guided velocity or scheduler index')
        steps.append(timestep.detach())
        if check_deployment:
            if i == 0:
                for k in keys:
                    solvers[k] = SanaTerminalBlendScheduler.from_scheduler(scheduler,weights[k])
                    solvers[k].set_timesteps(20, device=timestep.device)
                    states[k] = sample
            for k in keys:
                require(torch.equal(states[k],sample), 'Deployment solver changed a shared prefix state')
                states[k] = solvers[k].step(model_output,timestep,states[k],return_dict=False)[0]
        if i == 18:
            current_inputs['previous_velocity'] = model_output.detach().clone()
        elif i == 19:
            current_inputs.update(current_velocity=model_output.detach().clone(), terminal_input=sample.detach().clone())
            # The stock step mutates its history and index. Save the pre-update
            # state and drop the instance-bound observation methods from our copy.
            saved = copy(scheduler)
            saved.model_outputs = list(scheduler.model_outputs)
            for method in ('step','dpm_solver_first_order_update','multistep_dpm_solver_second_order_update'):
                saved.__dict__.pop(method, None)
            terminal.update(scheduler=saved, timestep=timestep.detach())
        actual = step(model_output, timestep, sample, *args, **kwargs)
        if i == 19:
            terminal['stock_latent'] = actual[0].detach().clone()
        return actual

    with ExitStack() as stack:
        stack.enter_context(pipe.transformer.register_forward_pre_hook(before,with_kwargs=True))
        stack.enter_context(patch.object(scheduler,'step',observe_step))
        stack.enter_context(patch.object(scheduler,'dpm_solver_first_order_update',observe_first))
        stack.enter_context(patch.object(scheduler,'multistep_dpm_solver_second_order_update',observe_second))
        original = generate_one(pipe,'sana',row,1024,20)
    times = torch.stack(steps).cpu().tolist()
    branches = torch.stack(denoiser).cpu().tolist()
    require(times == spec['timesteps'] == scheduler.timesteps.tolist() and scheduler.sigmas.tolist() == spec['sigmas']
            and branches == [[t,t] for t in times] and orders == [1]+[2]*18+[1] and scheduler.step_index == 20
            and pipe.guidance_scale == 4.5, 'Different CFG, denoiser calls, solver updates or noise grid')
    require(original.size == (1024,1024) and original.mode == 'RGB', 'Unexpected stock output')
    images = {}
    for k in keys:
        z = fork_last_step(terminal['scheduler'],current_inputs['current_velocity'],current_inputs['previous_velocity'],
                           terminal['timestep'],current_inputs['terminal_input'],weights[k])
        if check_deployment:
            require(torch.equal(states[k],z), 'Candidate fork and production scheduler returned different latents')
        image = decode(pipe,z)
        if k == zero:
            require(torch.equal(z,terminal['stock_latent']) and image.mode == original.mode and image.size == original.size
                    and image.tobytes() == original.tobytes(), 'Zero replay differs from original stock latent or RGB')
        require(image.size == (1024,1024) and image.mode == 'RGB', 'Unexpected suffix decode')
        latents[k] = tensor_hash(z)
        images[k] = image
    trace = dict(timesteps=times,sigmas=scheduler.sigmas.tolist(),denoiser_timesteps=branches,solver_orders=orders,
                 inputs={k:tensor_hash(v) for k,v in current_inputs.items()}, latent_sha256=latents,
                 deployed_latent_sha256={k:tensor_hash(v) for k,v in states.items()},
                 stock_latent_sha256=tensor_hash(terminal['stock_latent']), stock_rgb_sha256=sha256(original.tobytes()).hexdigest(),
                 rgb_sha256={k:sha256(im.tobytes()).hexdigest() for k,im in images.items()})
    return images, trace
