"""CPU FID cotangents and a rank-one physical SANA UP step at matched activation-weighted radius."""
from numbers import Integral
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch

from pixart_fid_cotangent import fid_cotangent
import sana_ff_up_geometry as geometry
from verify_deployment_table import gaussian_fid
from verify_flux_prompt_gain import require


RIDGE_FRACTION = 1e-4
CHECK_SEED = 174139


def cotangents(x,reference):
    """Differentiate full empirical FID once. Check three fixed directions with independent scalar FIDs."""
    base, adjoint = fid_cotangent(x,reference)
    x,y = np.asarray(x,dtype=np.float64),np.asarray(reference,dtype=np.float64)
    check_fid = gaussian_fid(x,y)
    require(np.isfinite(check_fid) and abs(check_fid-base) <= 1e-8 + 1e-10*abs(base),
            'Independent sample-factor FID differs from cotangent origin')
    rng = np.random.default_rng(CHECK_SEED)
    translation = np.broadcast_to(rng.normal(size=x.shape[1]),x.shape)
    centered = rng.normal(size=x.shape)
    centered -= centered.mean(0)
    row = np.zeros_like(x)
    row[len(x)//2] = rng.normal(size=x.shape[1])
    # Unit-Frobenius directions permit the same step size in all three checks; the count
    # and feature dimension affect the step through the norm of the centered bank.
    norm = float(np.linalg.norm(x-x.mean(0)))
    step = 1e-5*max(1.,norm)
    checks = {}
    for name,axis in [('mean_shift',translation),('centered',centered),('single_row',row)]:
        direction = axis/np.linalg.norm(axis)
        slope = float(np.vdot(adjoint,direction))
        plus,minus = (gaussian_fid(x+sign*step*direction,y) for sign in (1,-1))
        finite = (plus-minus)/(2*step)
        tolerance = 2e-7 + 2e-4*abs(slope) + 128*np.finfo('float64').eps*(1+abs(plus)+abs(minus))/step
        require(np.isfinite(finite) and abs(slope-finite) <= tolerance, 'FID direction check failed at '+name)
        checks[name] = dict(analytic=slope,finite_difference=finite,absolute_error=abs(slope-finite),
                            tolerance=float(tolerance))
    return base, adjoint, dict(independent_fid=check_fid,seed=CHECK_SEED,step=step,directions=checks)


def teacher_step():
    """Reconstruct the continuous pre-rounding historical teacher step and verify its packed endpoint."""
    g = geometry
    geometry_path = g.OUT/'geometry.json'
    receipt = g.read(geometry_path)
    plan = g.read(g.OUT/'protocol.json')
    require(g.digest(geometry_path) == plan['source'][str(geometry_path.relative_to(g.ROOT))]
            and receipt['key'] == g.KEY, 'Historical teacher geometry differs from the physical fit')
    for path in (Path(g.__file__).resolve(),g.CAL/'activations'/(g.TEACHER+'.pt')):
        require(receipt['sources'][str(path.relative_to(g.ROOT))] == g.digest(path), 'Different teacher source at '+str(path))
    original_threads = torch.get_num_threads()
    original_precision = torch.get_float32_matmul_precision()
    try:
        # Match the actual historical CPU reduction and FP32 replay used by geometry.build().
        torch.set_num_threads(4)
        torch.set_float32_matmul_precision('highest')
        w,sub,main,outer,smooth,down,up = g.layers()
        x = g.cache('activations',w)
        z,target,pre,_ = g.replay(x,w,main,outer,smooth,down,up)
        delta,_ = g.rank_one_update(z,target-pre)
        require(delta.shape == (g.N,g.RANK) and delta.device.type == 'cpu' and delta.dtype == torch.float64
                and delta.isfinite().all(), 'Historical teacher update is not a finite logical FP64 matrix')
        for name,packed in [('stock',sub['lora_up']),('candidate',g.pack_up(sub['lora_up'],delta))]:
            path = g.OUT/(name+'_up.safetensors')
            require(g.digest(path) == receipt['overlays'][name], 'Unbound archived packed UP '+name)
            bank = load_file(str(path),device='cpu')
            require(set(bank) == {g.KEY} and bank[g.KEY].dtype == packed.dtype == torch.bfloat16
                    and torch.equal(bank[g.KEY].view(torch.int16),packed.view(torch.int16)),
                    'Reconstructed logical update does not reproduce physical BF16 '+name+' words')
        observed_rms = g.rms(z.double()@delta.T)
        require(np.isclose(observed_rms,receipt['continuous_correction_rms'],rtol=1e-10,atol=1e-12),
                'Pre-rounding teacher correction RMS differs from original calibration')
        return delta.contiguous()
    finally:
        torch.set_float32_matmul_precision(original_precision)
        torch.set_num_threads(original_threads)


def solve(gradient,gram,token_count,teacher):
    """Minimize <G,D> over rank-one D with ||D C^1/2||_F equal to the continuous teacher norm.

    G is the sum of per-prompt, per-token FID gradient outer products, with the global FID
    row normalization already present in its cotangent. Only the raw activation Gram is
    divided by the total number of token rows (including both CFG branches).
    """
    require(all(isinstance(a,torch.Tensor) and a.device.type == 'cpu' and a.dtype == torch.float64
                and a.ndim == 2 and a.isfinite().all() for a in (gradient,gram,teacher)),
            'Expected finite CPU FP64 moment matrices')
    require(gradient.shape == teacher.shape and min(gradient.shape) > 0 and gram.shape == (gradient.shape[1],)*2
            and isinstance(token_count,Integral) and not isinstance(token_count,bool) and token_count > 0,
            'Wrong logical UP, Gram or token count')
    require(torch.allclose(gram,gram.T,rtol=1e-12,atol=1e-14*float(gram.abs().max())), 'Nonsymmetric logical activation Gram')
    raw = (gram+gram.T)*(.5/int(token_count))
    eigenvalues, axes = torch.linalg.eigh(raw)
    ridge = float(raw.diagonal().mean())*RIDGE_FRACTION
    require(ridge > 0 and eigenvalues[0] >= -64*torch.finfo(raw.dtype).eps*len(raw)*eigenvalues[-1],
            'Empty or indefinite logical activation Gram')
    values = eigenvalues + ridge
    sqrt = (axes*values.sqrt())@axes.T
    inverse = (axes*values.rsqrt())@axes.T
    teacher_white = teacher@sqrt
    rho = float(teacher_white.norm())
    whitened = gradient@inverse
    u,s,vh = torch.linalg.svd(whitened,full_matrices=False)
    require(rho > 0 and s[0] > 0, 'Historical teacher trust radius or FID slope is zero')
    direction = (-rho*u[:,:1])@(vh[:1]@inverse)
    white = direction@sqrt
    radius = float(white.norm())
    slope = float((gradient*direction).sum())
    optimum = -rho*float(s[0])
    require(np.isclose(radius,rho,atol=0.,rtol=1e-9) and np.isclose(slope,optimum,atol=0.,rtol=1e-9),
            'SANA UP rank-one step missed its radius or theoretical linearized FID optimum')
    dot = float((teacher_white*white).sum())
    def raw_rms(update):
        return float(((update@raw*update).sum().clamp_min(0.)/update.shape[0]).sqrt())
    energy = float(s.square().sum())
    stats = dict(token_count=int(token_count),raw_gram_eigenvalues=eigenvalues.tolist(),ridge_fraction=RIDGE_FRACTION,
                 ridge=ridge,rho=rho,weighted_direction_norm=radius,fid_slope=slope,optimal_fid_slope=optimum,
                 teacher_fid_slope=float((gradient*teacher).sum()),weighted_dot_teacher=dot,
                 weighted_cos_teacher=dot/(rho*radius),
                 weighted_relative_distance=float((white-teacher_white).norm())/rho,
                 direction_raw_output_rms=raw_rms(direction),teacher_raw_output_rms=raw_rms(teacher),
                 raw_dot_teacher=float((direction*teacher).sum()),
                 raw_cos_teacher=float(((direction/direction.norm())*(teacher/teacher.norm())).sum()),
                 whitened_energy=energy,top_energy=float(s[0].square()),top_energy_fraction=float(s[0].square())/energy,
                 singular_values=s.tolist())
    return direction.contiguous(), stats
