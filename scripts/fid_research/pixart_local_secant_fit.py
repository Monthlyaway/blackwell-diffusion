"""Fit native PixArt text gains to empirical image FID using physical K/V output differences."""
import argparse
from datetime import datetime, timezone
import fcntl
from pathlib import Path
import time

import numpy as np
import torch

import pixart_gain_finite_difference as fd
import pixart_trajectory_gain as parent
from blackwell_quant.evaluation import ImageEvaluator
from blackwell_quant.runtime import load_pipeline, replace_layers
from compare_flux_supervisors import read_feature
from pixart_last_step_fit import STATE, read, sha_tensor
from pixart_last_step_paired2000 import objhash
from pixart_terminal_gradient import digest, load_tensors, record
from pixart_trajectory_metric import latent_cotangent, objective, training_reference
from pixart_trajectory_panel import load

OUT = parent.OUT.parent / 'trajectory_local_kv_secant_v1'
PEER = parent.OUT / 'fit'
PHYSICAL = fd.OUT / 'fit'
DIAGNOSTIC = OUT.parent / 'text_kv_mask_diagnostic_v1/secant_rounding60.json'


def register():
    spec, _ = load()
    plan = dict(center=spec['center'], radius=fd.H, fit_manifest=spec['panels']['fit']['manifest'],
        parent_protocol=digest(parent.OUT/'protocol.json'), parent_implementation=digest(parent.OUT/'implementation.json'),
        physical_protocol=digest(fd.OUT/'protocol.json'), physical_implementation=digest(fd.OUT/'implementation.json'),
        motivation=digest(DIAGNOSTIC), real_training=spec['real2500'], n=40, scorer=spec['scorer'],
        objective='Identical empirical FID of 40 center-generated images versus 2500 independent training real images. '
                  'Reuse image features, their FID cotangents, center traces, native weights and seeds from the original full VJP.',
        method='For each of the 56 static caption K/V projections, evaluate the native output twice on each trace at the '
               'two packed BF16 weight endpoints. Contract this local physical secant with the output cotangent at each '
               'of all 20 denoising steps. Keep original input Jacobians, solver, CFG, VAE and image-feature cotangent.',
        gate='With both measured 2-vectors in K,V gain units, promote only if candidate has nonzero norm, its cosine to the '
             'actual full-image FID central difference is strictly positive, and strictly exceeds the full STE cosine. '
             'A zero physical vector cannot promote. A zero full STE has baseline directional agreement zero for this gate.',
        validation='After this fit gate, use held-out FID100 with center and fixed .25/.5 steps. Test a winning physical '
                   'change on the 400 independent ordinary deployment prompts against center, original full STE and direct '
                   'physical FID difference. Per-row statistics and probe agreement are training diagnostics.')
    path = OUT/'fit_protocol.json'
    if path.exists():
        if read(path)['plan'] != plan:
            raise ValueError('Local secant protocol changed')
    else:
        if (PEER/'completion.json').exists() or (PHYSICAL/'completion.json').exists():
            raise ValueError('Register before either full FID40 fit outcome')
        record(path, dict(registered_utc=datetime.now(timezone.utc).isoformat(), plan=plan), immutable=True)
    return path


def bind(protocol):
    from pixart_kv_local_secant import NativeShadowKV
    import inspect
    sources = [Path(__file__), Path(inspect.getfile(NativeShadowKV)), Path(__file__).with_name('pixart_cache_center_vjp.py'),
               Path(__file__).with_name('pixart_gain_layer_contributions.py'), Path(__file__).with_name('pixart_same_graph_secant.py')]
    path = OUT/'fit_implementation.json'
    record(path, dict(protocol=digest(protocol), sources={str(p.resolve().relative_to(parent.ROOT)):digest(p) for p in sources}),
           immutable=True)
    return path


def compare_directions(new, exact, old):
    vectors = np.asarray([new, exact, old], dtype=np.float64)
    if vectors.shape != (3, 2) or not np.isfinite(vectors).all():
        raise ValueError('Expected finite K,V gain vectors')
    a = fd.cosine(vectors[0], vectors[1])
    b = fd.cosine(vectors[2], vectors[1])
    return dict(local_vs_physical=a, original_vs_physical=b,
                advance=a is not None and a > max(0., b if b is not None else 0.))


def check_inputs(spec, rows):
    fit = read(PEER/'completion.json')
    physical = read(PHYSICAL/'completion.json')
    cmp = read(PHYSICAL/'ste_comparison.json')
    execution = read(PEER/'execution.json')
    if (cmp['parent_fit'] != digest(PEER/'completion.json') or cmp['secant_fit'] != digest(PHYSICAL/'completion.json')
            or physical['run'] != digest(PHYSICAL/'execution.json') or fit['run'] != digest(PEER/'execution.json')
            or execution['impl'] != digest(parent.OUT/'implementation.json') or execution['rows'] != [r['id'] for r in rows]
            or execution['gains'] != spec['center'] or not physical['reused_parent_center']):
        raise ValueError('Incompatible measured center or physical probes')
    if len(rows) != 40 or fit['n'] != 40 or spec['panels']['fit']['manifest'] != physical['fit_manifest']:
        raise ValueError('Expected the same preregistered fit panel')
    center = read(parent.OUT/'fit_center_features.json')
    features, _ = read_feature(parent.OUT/'fit_center_features.npz', rows, center['archive_sha256'], center['source'])
    real = training_reference(rows)
    loss, cot = objective(features, real)
    if (sha_tensor(torch.from_numpy(features)) != fit['features'] or fit['features'] != physical['center_features']
            or sha_tensor(torch.from_numpy(real)) != physical['real_features']
            or abs(loss-fit['fid']) > 1e-7 or abs(loss-physical['center_fid']) > 1e-7):
        raise ValueError('Expected identical feature-level FID objective and cotangents')
    # Parent per-row receipts bind the exact cotangents used by the original adjoint.
    # BLAS team size may affect the last FP64 bits when recomputing the same SVD.
    from pixart_cache_center_vjp import read_feature_cotangent
    for i, row in enumerate(rows):
        cached = read_feature_cotangent(row['filename'])
        if cached is not None:
            if not np.allclose(cached,cot[i],rtol=1e-9,atol=1e-12):
                raise ValueError('Captured FID derivative disagrees with empirical objective')
            cot[i] = cached
    return fit, physical, features, cot


def row_sources(row, fit, feature, cot):
    stem = row['filename']
    trace = PEER/'captures'/(stem+'.pt')
    png = PEER/'images'/(stem+'.png')
    source = PEER/'gradients'/(stem+'.json')
    receipt = read(PEER/'rows'/(stem+'.json'))
    old = read(source)
    keys = dict(run=fit['run'], id=row['id'], trace=digest(trace), png=digest(png))
    if (any(old[k] != v or receipt[k] != v for k,v in keys.items()) or receipt['seed'] != row['seed']
            or old['cotangent'] != sha_tensor(torch.from_numpy(cot))
            or old['feature'] != sha_tensor(torch.from_numpy(feature))):
        raise ValueError('Original trace or per-image loss changed')
    return trace, png, old, digest(source)


def compute(rows, spec, impl):
    from pixart_kv_local_secant import NativeShadowKV
    from pixart_native_vjp import NativePixArtVJP
    from pixart_same_graph_secant import same_graph_vjp
    from pixart_cache_center_vjp import read_center_vjp
    parent.runtime()
    started = time.monotonic()
    fit, physical, features, cot = check_inputs(spec, rows)
    if fit['per_row_receipts'] != objhash([digest(PEER/'gradients'/(r['filename']+'.json')) for r in rows]):
        raise ValueError('Changed original gradient receipts')
    ex = OUT/'fit_execution.json'
    record(ex, dict(implementation=digest(impl), original_fit=digest(PEER/'completion.json'),
                    physical_fit=digest(PHYSICAL/'completion.json'), center=spec['center'], rows=[r['id'] for r in rows],
                    features=fit['features'], real_features=physical['real_features'], cotangents=sha_tensor(torch.from_numpy(cot)),
                    device=torch.cuda.get_device_name()), immutable=True)
    run = digest(ex)
    pipe = load_pipeline('pixart')
    replace_layers(pipe.transformer, STATE, 'native')
    pipe.transformer.eval().requires_grad_(False)
    pipe.vae.eval().requires_grad_(False)
    pipe.vae.enable_gradient_checkpointing()
    control = parent.FixedPixArtDown(pipe.transformer)
    ops = NativePixArtVJP(pipe.transformer)
    shadow = NativeShadowKV(pipe, ops, center=spec['center'], h=fd.H)
    gains = torch.tensor(spec['center'], device=ops.device, dtype=torch.float32, requires_grad=True)
    gpu = cpu = None
    terms = []
    paths = []
    with control.enabled():
        for i, row in enumerate(rows):
            path = OUT/'gradients'/(row['filename']+'.json')
            trace_path, png, original, source = row_sources(row, fit, features[i], cot[i])
            if not path.exists():
                trace = load_tensors(trace_path)
                cached = read_center_vjp(png, trace['x0'], features[i], cot[i])
                if cached is not None:
                    dx, _, image_audit = cached
                else:
                    if cpu is None:
                        gpu = ImageEvaluator(device='cuda', batch_size=8)
                        cpu = ImageEvaluator(device='cpu', batch_size=1)
                        cpu._inception().eval().requires_grad_(False)
                    dx, image_audit = latent_cotangent(pipe, gpu, cpu, trace['x0'], png, features[i], cot[i])
                raw_gradient, raw, observed = same_graph_vjp(pipe, shadow, trace, dx, gains, archived=original)
                gradient = np.asarray(observed['local_gradient'], dtype=np.float64)
                steps = np.asarray(observed['local_per_step_gains'], dtype=np.float64)
                if (steps.shape != (20,2) or gradient.shape!=(2,) or not np.isfinite(steps).all()
                        or not np.allclose(steps.sum(0), gradient, rtol=1e-5, atol=1e-8)
                        or any(s['prediction_relative_l2'] != 0. for s in raw['steps'])
                        or raw['kv_sha256'] != original['trajectory_audit']['kv_sha256'] or not image_audit['exact_rgb']):
                    raise ValueError('Shared-backward projection differs from the native center replay or its local gain sum')
                # Both sets of parameter contractions sampled the same native output gradients and latent adjoints.
                trajectory = dict(raw, per_step_gains=steps.tolist(),
                                  steps=[dict(s, gain_gradient=v.tolist()) for s,v in zip(raw['steps'],steps,strict=True)])
                record(path, dict(run=run, id=row['id'], original_gradient=source, gradient=gradient.tolist(),
                                  image=image_audit, reused_image_vjp=cached is not None, trajectory=trajectory,
                                  local=observed['slope_audit'], layers=observed['local_layers'],
                                  same_replay_ste=raw_gradient.tolist(), same_replay_ste_layers=observed['ste_layers'],
                                  same_replay_ste_steps=raw['per_step_gains'], ste_repeat=observed['ste_repeat']),immutable=True)
                del trace
            item = read(path)
            if (item['run'], item['id'], item['original_gradient']) != (run, row['id'], source):
                raise ValueError('Changed local gain gradient on resume')
            paths.append(path)
            terms.append(item['gradient'])
            print('local physical K/V FID adjoint', i+1, '/', len(rows), flush=True)
    gradient = np.sum(terms, axis=0).tolist()
    exact = physical['fid_secant']['components']
    ste = fit['full_gradient']
    decision = compare_directions(gradient, exact, ste)
    audits = [read(path) for path in paths]
    moments = {}
    for branch in ('positive','negative'):
        moments[branch] = {}
        for axis in ('K','V'):
            a2,s2,dot,zero,count = np.sum([r['local']['branches'][branch][axis]['moments'] for r in audits],axis=0)
            moments[branch][axis] = dict(cosine=float(dot/np.sqrt(a2*s2)) if a2*s2>0 else None,
                                         zero_secant_fraction=float(zero/count))
    same_replay = np.sum([r['same_replay_ste'] for r in audits],axis=0).tolist()
    physical_calls = sum(r['local']['physical_endpoint_calls'] for r in audits)
    if physical_calls != 40*56*2:
        raise ValueError('Incomplete native output probes')
    record(OUT/'fit.json', dict(run=run,n=len(rows),fid=fit['fid'],reference_n=2500,gradient=gradient,
           physical=exact,original_ste=ste,**decision,center=spec['center'],h=fd.H,
           per_row_receipts=objhash([digest(p) for p in paths]),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
           same_replay_ste=same_replay, archived_vs_repeated_ste_cosine=fd.cosine(ste,same_replay),
           same_replay_comparison=compare_directions(gradient,exact,same_replay),
           new_full_generations=0,local_projections=physical_calls,local_gpu_slope_stats=moments,
           reused_image_vjps=sum(r['reused_image_vjp'] for r in audits),
           wall_seconds_this_attempt=time.monotonic()-started), immutable=True)
    print('local K/V FID40:', gradient, 'physical:', exact, 'original STE:', ste, decision, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('register','bind','fit'))
    args = parser.parse_args()
    protocol = register()
    if args.stage == 'register':
        return
    with (OUT/'.fit.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        impl = bind(protocol)
        if args.stage == 'fit' and not (OUT/'fit.json').exists():
            spec, panels = load()
            compute(panels['fit'], spec, impl)


if __name__ == '__main__':
    main()
