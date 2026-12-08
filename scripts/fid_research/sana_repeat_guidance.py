"""Calibrate diagonal CFG gains from repeated native SANA velocities on the same latent."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from safetensors import safe_open
from scipy.stats import spearmanr
import torch

import sana_cfg_distribution as cfg

BASE, BOUNDS = cfg.BASE, cfg.BOUNDS
OUT = cfg.OUT.parent / 'repeat_guidance_v1'
require, read, freeze, digest = cfg.require, cfg.read, cfg.freeze, cfg.digest
NATIVE = ('native', 'native_repeat')
CANDIDATES = ('stock', 'repeat_tied', 'repeat_channel', 'mse_step', 'fd_step')


def repeat_moments(u0, d0, u1, d1):
    """Each [T,space,C] prompt contributes raw sufficient statistics, with equal pixel weight."""
    u0, d0, u1, d1 = (np.asarray(x, dtype=np.float64) for x in (u0,d0,u1,d1))
    require(u0.ndim == 3 and all(a.shape == u0.shape and np.isfinite(a).all() for a in (u0,d0,u1,d1)),
            'Expected finite, aligned native branch arrays')
    du, dd = u0-u1, d0-d1
    dc = du+dd
    mean = lambda x: x.mean(axis=1)
    power0, power1 = mean(d0*d0), mean(d1*d1)
    return dict(power_d=(power0+power1)*.5, noise_d=mean(dd*dd)*.5, noise_u=mean(du*du)*.5,
                noise_c=mean(dc*dc)*.5, noise_ud=mean(du*dd)*.5, cross_power_d=mean(d0*d1),
                mean_diff_d=mean(dd), mean_diff_u=mean(du), mean_diff_c=mean(dc),
                power0_d=power0, power1_d=power1, mean_d=mean((d0+d1)*.5),
                noise_guided=mean((du+BASE*dd)**2)*.5)


def merge(blocks):
    return {key: np.mean([block[key] for block in blocks], axis=0) for key in blocks[0]}


def fit_gain(moments, *, tied=False):
    total, noise, cross = (np.asarray(moments[k], dtype=np.float64)
                           for k in ('power_d', 'noise_d', 'noise_ud'))
    require(total.ndim == 2 and total.shape == noise.shape == cross.shape
            and all(np.isfinite(a).all() for a in (total,noise,cross)) and min(total.min(),noise.min()) >= 0,
            'Invalid native repeat sufficient statistics')
    if tied:
        total, noise, cross = (a.mean(axis=1, keepdims=True) for a in (total,noise,cross))
    num = BASE*(total-noise)-cross
    ratio = np.divide(num, total, where=total>0, out=np.full_like(total, BASE))
    return np.clip(ratio, *BOUNDS)


def guided(u, d, gain):
    scale = torch.as_tensor(gain, dtype=torch.float32)
    if scale.ndim == 1:
        scale = scale[:, None]
    require(u.dtype == d.dtype == torch.float32 and u.ndim == 3 and u.shape == d.shape
            and scale.ndim == 2 and scale.shape[0] in (1, u.shape[0]) and scale.shape[1] in (1, u.shape[2]),
            'Unexpected per-step/channel CFG layout')
    return u + d * scale[:, None, :]


def arrays(obj):
    if isinstance(obj, dict):
        return {k: arrays(v) for k, v in obj.items()}
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (list, tuple)):
        return [arrays(x) for x in obj]
    return obj


def native_fields(row, binding):
    # The teacher tensor in the archive is never materialized when fitting gains.
    path = cfg.ls.cap.CACHE / (row['filename'] + '.safetensors')
    with safe_open(path, framework='pt', device='cpu') as archive:
        require(archive.metadata() == dict(id=row['id'], run=binding['run'], seed=str(row['seed'])),
                'Changed native fields')
        fields = {a:archive.get_tensor(a) for a in NATIVE}
    require(all(x.shape == (20,2,32,32,32) and x.dtype == torch.bfloat16 for x in fields.values()),
            'Unexpected captured field shape or precision')
    return fields


def repeat_block(inputs):
    return repeat_moments(*(v.numpy() for a in NATIVE for v in inputs[a]))


def noise_summary(m):
    require(np.allclose(m['noise_u']+2*m['noise_ud']+m['noise_d'],m['noise_c'], atol=1e-12)
            and np.allclose(m['noise_u']+2*BASE*m['noise_ud']+BASE**2*m['noise_d'], m['noise_guided'],atol=1e-12)
            and np.allclose(m['power_d']-m['noise_d'], m['cross_power_d'], atol=1e-12), 'Repeat identities failed')
    un, dn, cn, ud = (m[key] for key in ('noise_u', 'noise_d', 'noise_c', 'noise_ud'))
    def divide(a,b):
        return np.divide(a,b,out=np.zeros_like(a),where=b>0)
    def scalar_features(a):
        u, d, c, cross = (a[key] for key in ('noise_u', 'noise_d', 'noise_c', 'noise_ud'))
        return dict(noise_u=u,noise_d=d,noise_c=c,noise_ud=cross,
                    repeat_noise_share_d=float(d/a['power_d']),
                    signal_to_noise_d=float((a['power_d']-d)/d),
                    repeat_corr_ud=float(cross/np.sqrt(u*d)),noise_guided=a['noise_guided'],
                    condition_increment_noise=BASE**2*d, signed_guided_cross_term=2*BASE*cross,
                    energy_call1_to_call0=a['power1_d']/a['power0_d'])
    return dict(step_channel=m, noise_share_d=divide(dn,m['power_d']),
                signal_power_estimate=m['power_d']-dn, snr_d=divide(m['power_d']-dn,dn),
                repeat_corr_ud=divide(ud,np.sqrt(un*dn)),
                by_step=[scalar_features({k:v[i].mean() for k,v in m.items()}) for i in range(len(dn))],
                pooled=scalar_features({k:v.mean() for k,v in m.items()}),
                # Signed ordered differences aggregated across all space and prompts in each step/channel cell.
                ordered_difference_mean_square_share={
                    name: float((m['mean_diff_'+name]**2).sum()/(2*m['noise_'+name].sum()))
                    for name in ('u','d','c')})


def study_sources():
    rows, _, binding = cfg.ls.sources()
    require(binding == read(cfg.ls.OUT/'binding.json') and binding['capture_sha256'] == cfg.CAPTURE,
            'Different same-input velocity archive or split')
    parent = read(cfg.OUT/'fit.json')
    require(parent['design'] == cfg.DESIGN and parent['fit'] == binding['fit']
            and parent['bounds'] == list(BOUNDS), 'Different original CFG schedule fit')
    plan = dict(capture_sha256=cfg.CAPTURE, fit=binding['fit'], heldout=binding['heldout'], cfg_base=BASE,
        bounds=list(BOUNDS), fit_forecasts=['repeat_tied','repeat_channel'], comparisons=list(CANDIDATES),
        objective='MSE to the repeat-conditional mean native guided output. Uncentered moments retain conditional '
                  'means. Per step, g=clip((4.5*(E[d^2]-Ndd)-Nud)/E[d^2],2.25,6.75), '
                  'Ndd=E[(d0-d1)^2]/2, Nud=E[(u0-u1)(d0-d1)]/2. For the tied comparator pool '
                  'numerator and denominator over all channels before division. If E[d^2]=0, retain 4.5.',
        evaluation='Fixed native trajectory from call 0. All five settings evaluated against BF16 at fixed CFG 4.5, '
                   'on each of both measured native draws. Report population-covariance 32D Gaussian FD/32, pixel/channel MSE, '
                   'per-step, per-prompt and delete-one. Each schedule independently modifies only FP32 u+g*(c-u).',
        scalar_fit_sha256=digest(cfg.OUT/'fit.json'), ordered_capture_receipts=binding['ordered_receipts'],
        driver_sha256=digest(Path(__file__)), dependencies={p.name:digest(p) for p in
            (Path(cfg.__file__),Path(cfg.fd.__file__),Path(cfg.ls.__file__),Path(cfg.ls.cap.__file__))})
    freeze(OUT/'design.json',plan)
    return rows,binding,parent


def fit(rows, binding, old):
    train = []
    for row in rows[:8]:
        raw = native_fields(row,binding)
        train.append(repeat_block({a:cfg.branches(raw[a]) for a in NATIVE}))
    m = merge(train)
    schedules = {k:old['schedules'][k] for k in ('stock','mse_step','fd_step')}
    schedules.update(repeat_channel=fit_gain(m),repeat_tied=fit_gain(m,tied=True))
    h = digest(OUT/'design.json')
    leaveout = [fit_gain(merge(train[:i]+train[i+1:])) for i in range(8)]
    diag = np.asarray(schedules['repeat_channel'])
    total = m['power_d']
    require(np.all(total>0), 'Degenerate observed cell')
    pure_d = BASE*(1-m['noise_d']/total)
    fit_record = dict(design_sha256=h, fit=binding['fit'], schedules=schedules, train=noise_summary(m),
        raw_unclipped_channel=pure_d-m['noise_ud']/total, raw_unclipped_delta_only=pure_d,
        with_covariance_minus_delta_only=-m['noise_ud']/total,
        train_leave_one_gains=leaveout, max_leave_one_gain_change=float(np.max(np.abs(np.stack(leaveout)-diag))),
        noise_share_d_by_prompt=[float(x['noise_d'].mean()/x['power_d'].mean()) for x in train])
    freeze(OUT/'fit.json',arrays(fit_record))
    return read(OUT/'fit.json')['schedules']


def evaluate(rows,binding,schedules):
    moments, errors, channel_errors, repeats = {}, {}, {}, []
    branch_err = []
    for row in rows[8:]:
        data = cfg.ls.load_row(row,binding)
        inputs = {a:cfg.branches(data[a]) for a in (*NATIVE, 'teacher')}
        target = cfg.guided(*inputs['teacher'], BASE)
        moments.setdefault('target',[]).append(cfg.fd.batch_moments(target))
        repeats.append(repeat_block(inputs))
        oracle = {}
        tu, td = inputs['teacher']
        for a in NATIVE:
            u,d = inputs[a]
            du = u.double()-tu.double()
            dd = d.double()-td.double()
            oracle[a] = {k:v.mean(1).numpy() for k,v in dict(u=du**2,d=dd**2,c=(du+dd)**2,ud=du*dd).items()}
            for name in CANDIDATES:
                value = guided(u,d,schedules[name])
                loss = (value.double()-target.double()).square().mean(1).numpy()
                key = a+'/'+name
                moments.setdefault(key,[]).append(cfg.fd.batch_moments(value))
                errors.setdefault(key,[]).append(loss.mean(1))
                channel_errors.setdefault(key,[]).append(loss)
        branch_err.append(oracle)
    full = {}
    for key, values in errors.items():
        gauss=(moments[key],moments['target'])
        metric=cfg.evaluate_metric(gauss,values)
        metric['per_prompt']=[cfg.evaluate_metric(gauss,values,only=i) for i in range(len(values))]
        metric['delete_prompt']=[cfg.evaluate_metric(gauss,values,drop=i)['average'] for i in range(len(values))]
        metric['mse_step_channel']=np.mean(channel_errors[key],0)
        full[key]=metric
    hold = merge(repeats)
    noise = noise_summary(hold)
    fit_record = read(OUT/'fit.json')
    fit_noise = fit_record['train']
    valid = np.asarray(fit_noise['noise_share_d'])
    diagnostic = noise['noise_share_d']
    channel_rank = [float(spearmanr(t,q).statistic) for t,q in zip(valid,diagnostic,strict=True)]
    noise['fit_vs_heldout_noise_share_stepwise_spearman_across_channels']=channel_rank
    noise['fit_vs_heldout_spearman_all_cells']=float(spearmanr(valid.ravel(),diagnostic.ravel()).statistic)
    noise['noise_share_d_by_prompt']=[float(m['noise_d'].mean()/m['power_d'].mean()) for m in repeats]
    oracle_means={a:merge([o[a] for o in branch_err]) for a in NATIVE}
    per_draw_guided=[full[a+'/stock']['mse_step_channel'] for a in NATIVE]
    noise['guided_repeat_half_mse_over_mean_native_teacher_mse']=float(hold['noise_guided'].mean()/np.mean(per_draw_guided))
    noise['d_repeat_half_mse_over_mean_native_teacher_mse']=float(hold['noise_d'].mean()/np.mean([oracle_means[a]['d'] for a in NATIVE]))
    parent = read(cfg.OUT/'result.json')
    for a in NATIVE:
        for name in ('stock','mse_step','fd_step'):
            key=a+'/'+name
            for stat in ('fd','mse'):
                require(np.allclose(full[key]['by_step'][stat],parent['measures'][key]['by_step'][stat],atol=1e-11,rtol=1e-10),
                        'Original guided-velocity study does not reproduce')
    result=dict(fit_sha256=digest(OUT/'fit.json'), heldout_ids=binding['heldout'],
        timesteps=parent['timesteps'], heldout_noise=noise, heldout_native_teacher_moments=oracle_means, metrics=full)
    freeze(OUT/'result.json',arrays(result))
    print(json.dumps({k:v['average'] for k,v in full.items()},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['fit','evaluate','verify'])
    args=parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU-only replay')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    if args.stage!='fit':
        require((OUT/'fit.json').exists(),'Freeze coefficients before measuring held-out trajectories')
    with torch.inference_mode():
        rows,binding,old=study_sources()
        schedules=fit(rows,binding,old)
        if args.stage!='fit':
            if args.stage=='verify':
                require((OUT/'result.json').exists(),'No held-out measurement to verify')
            evaluate(rows,binding,schedules)
