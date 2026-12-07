"""Native four-step Euler path, measured trajectory geometry and a terminal-only quadrature."""
from functools import wraps
import hashlib

from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.schedulers.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteSchedulerOutput
import numpy as np
import torch

from flux_quadrature_protocol import SCHEDULE, require


def tensor_sha(tensor):
    a = tensor.detach().to('cpu').contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(a).cast('B')).hexdigest()


def add_contrast(stock, velocities, coefficients):
    require(len(velocities) == 4 and len(coefficients) == 4 and abs(sum(coefficients)) < 1e-10
            and all(v.shape == stock.shape and v.dtype == stock.dtype and v.device == stock.device for v in velocities),
            'Expected four same-shape velocities and a zero-sum quadrature')
    if not any(coefficients):
        return stock
    last = velocities[-1].float()
    delta = (velocities[0].float() - last) * coefficients[0]
    for v, weight in zip(velocities[1:3], coefficients[1:3], strict=True):
        delta.add_(v.float() - last, alpha=weight)
    return (stock.float() + delta).to(stock.dtype)


class TerminalQuadratureScheduler(FlowMatchEulerDiscreteScheduler):
    """Keep three velocity tensors until the ordinary fourth Euler update has completed."""
    @wraps(FlowMatchEulerDiscreteScheduler.set_timesteps)
    def set_timesteps(self, *args, **kwargs):
        self._previous = []
        return super().set_timesteps(*args, **kwargs)

    def configure(self, coefficients):
        require(len(coefficients) == 4 and all(np.isfinite(coefficients)) and abs(sum(coefficients)) < 1e-10
                and sum(map(abs,coefficients)) <= .5 + 1e-12, 'Invalid terminal quadrature weights')
        self._coefficients = tuple(coefficients)
        self._previous = []

    def step(self, model_output, timestep, sample, *args, return_dict=True, **kwargs):
        base = super().step(model_output, timestep, sample, *args, return_dict=False, **kwargs)[0]
        idx = self.step_index
        require(len(self._previous) == idx-1 and 1 <= idx <= 4 and len(self.timesteps) == 4,
                'Unexpected four-step trajectory order')
        if idx < 4:
            self._previous.append(model_output.detach().clone())
        else:
            base = add_contrast(base, [*self._previous, model_output], self._coefficients)
            self._previous.clear()
        return FlowMatchEulerDiscreteSchedulerOutput(prev_sample=base) if return_dict else (base,)


def trajectory_stats(velocities, stock):
    v = torch.stack(tuple(velocities)).detach().cpu().reshape(4,-1).double()
    z = stock.detach().cpu().reshape(-1).double()
    require(v.shape[1] == z.numel() and torch.isfinite(v).all() and torch.isfinite(z).all(), 'Invalid capture')
    gram = v @ v.T / v.shape[1]
    rms = float(z.square().mean().sqrt())
    norms = gram.diag().sqrt()
    require(rms > 0 and bool((norms > 0).all()), 'Zero trajectory or endpoint')
    return dict(velocity_gram=gram.tolist(),velocity_rms=norms.tolist(),stock_rms=rms,
                adjacent_cosine=(gram.diagonal(1)/(norms[:-1]*norms[1:])).tolist(),
                adjacent_difference_rms=((v[:-1]-v[1:]).square().mean(1).sqrt()).tolist())


def learn_geometry(stats):
    grams = np.asarray([s['velocity_gram'] for s in stats], dtype=np.float64)
    stock = np.asarray([s['stock_rms'] for s in stats], dtype=np.float64)
    require(grams.shape == (len(stock),4,4) and len(stock) > 0 and np.isfinite(grams).all() and
            np.allclose(grams,grams.transpose(0,2,1),rtol=0,atol=1e-12) and np.isfinite(stock).all()
            and np.all(stock>0), 'Invalid velocity geometry bank')
    helmert = np.asarray([[1,-1,0,0],[1,1,-2,0],[1,1,1,-3]]) / np.sqrt([[2],[6],[12]])
    eig, basis = np.linalg.eigh(helmert @ grams.mean(0) @ helmert.T)
    require(eig[-1] > 0 and np.min(eig) >= -max(1.,eig[-1])*1e-10, 'Invalid contrast Gram eigenvalues')
    b = basis[:,-1] @ helmert
    b *= 1 if b[np.argmax(abs(b))] > 0 else -1
    b[-1] = -b[:3].sum()
    energy = np.einsum('i,nij,j->n',b,grams,b)
    ratio = np.maximum(energy,0)**.5 / stock
    require(ratio.max() > 0, 'No temporal velocity contrast')
    scale = min(.04/ratio.max(), .5/abs(b).sum())
    c = b * scale
    c[-1] = -c[:3].sum()
    return dict(unit_direction=b.tolist(),scale=float(scale),coefficients=c.tolist(),
                eigenvalues=eig.tolist(),explained_fraction=float(eig[-1]/eig.sum()),pooled_gram=grams.mean(0).tolist(),
                training_relative_rms=(ratio*scale).tolist(),maximum_relative_rms=float(ratio.max()*scale))


def schedule_check(scheduler):
    require(scheduler.timesteps.tolist() == SCHEDULE['timesteps'] and
            scheduler.sigmas.tolist() == SCHEDULE['sigmas'] and not scheduler.config.stochastic_sampling and
            not scheduler.config.use_dynamic_shifting, 'Wrong Schnell Euler trajectory')


def from_history(config, start, velocities, hashes):
    require(len(velocities) == len(hashes) == 4, 'Incomplete velocity bank')
    sch = FlowMatchEulerDiscreteScheduler.from_config(config)
    sch.set_timesteps(sigmas=SCHEDULE['sigmas'][:-1], device=start.device)
    schedule_check(sch)
    z = start
    for t,v,h in zip(sch.timesteps, velocities, hashes, strict=True):
        z = sch.step(v,t,z,return_dict=False)[0]
        require(tensor_sha(z) == h, 'Replayed stock prefix differs from captured state')
    return z


@torch.inference_mode()
def decode(vae, processor, packed, factor=8):
    from diffusers import FluxPipeline
    latent = FluxPipeline._unpack_latents(packed,1024,1024,factor)
    latent = latent / vae.config.scaling_factor + vae.config.shift_factor
    result = vae.decode(latent,return_dict=False)[0]
    return processor.postprocess(result,output_type='pil')[0]
