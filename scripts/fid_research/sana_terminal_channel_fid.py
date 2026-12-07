"""Optimize the last SANA update by pulling the image-distribution FD back to its 32 channels."""
import argparse
from copy import deepcopy
import fcntl
import hashlib
import os
from pathlib import Path
import tempfile
import time

import numpy as np
from PIL import Image
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from pixart_clean_vjp import decoded_rgb_uint8
from pixart_fid_cotangent import fid_cotangent
from pixart_poll_winner import store_result
from pixart_terminal_cpu_scorer import cpu_features_and_vjp
import sana_terminal_blend as scalar
from sana_terminal_blend_register import ROOT, SOURCE, read, require, sha
from search_fid_features import fid_terms
from single_image_io import atomic_save_png
from verify_deployment_table import gaussian_fid

parent = scalar.OUT
out = parent.parent / 'terminal_channel_fid_v1'
cache = ROOT / 'artifacts/calibration/sana_terminal_channel_fid_v1'
source = scalar.render.source
RADII = (0.25, 0.5)


def channel_derivative(latent_gradient, velocity_difference, sigma):
    if latent_gradient.shape != velocity_difference.shape or velocity_difference.ndim != 3 or sigma <= 0:
        raise ValueError('Invalid terminal latent cotangent, velocity or sigma')
    return (-float(sigma) * latent_gradient.double() * velocity_difference.double()).sum((1, 2))


def bind():
    provenance = read(parent/'feature_verification.json')
    require(provenance['feature_archive'] == sha(parent/'features.npz') and
            provenance['source'] == sha(parent/'result.json') and provenance['fitted'] == sha(parent/'fit.json'),
            'Invalid scalar controls')
    inputs = [out/'protocol.json', parent/'design.json', parent/'fit.json', parent/'feature_verification.json',
              SOURCE/'render.json', SOURCE/'scoring_inputs.json', Path(__file__), Path(scalar.render.__file__)]
    for function in (fid_cotangent, cpu_features_and_vjp, decoded_rgb_uint8, channel_derivative, gaussian_fid,
                     scalar.load_split, source.guided):
        inputs.append(Path(function.__code__.co_filename))
    store_result(out/'binding.json', {str(p.resolve().relative_to(ROOT)): sha(p) for p in inputs})
    design = read(parent/'design.json')['design']
    require(read(parent/'fit.json')['image_coefficient'] == -.5 and torch.get_num_threads() == design['cpu_threads'] == 3
            and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Expected registered scalar control and CPU backend')
    return design


def decoder_model():
    model = source.AutoencoderDC.from_pretrained(source.VAE, variant='bf16', torch_dtype=torch.bfloat16, local_files_only=True)
    return model.eval().requires_grad_(False).to(memory_format=torch.channels_last)


def native_state(index, row, data, run):
    path = SOURCE/'rows'/(row['filename']+'.json')
    require(sha(path) == read(SOURCE/'render.json')['row_sha256'][index], 'Different source trajectory')
    entry = read(path)
    x, scheduler = scalar.render.prefix(data, row['seed'], entry['prefix'])
    v = source.guided(data[run][-1], 4.5)
    diff = source.guided(data[run][-2], 4.5) - v
    stock = 'stock' if run == 'native' else 'repeat'
    require(source.tensor_sha(v) == entry['flow'][stock], 'Wrong terminal velocity')
    return x, scheduler, v, diff, entry, stock


def updated(state, coefs):
    x, scheduler, v, diff, _, _ = state
    gains = torch.as_tensor(coefs, dtype=v.dtype).reshape(32, 1, 1)
    return deepcopy(scheduler).step((v + gains*diff).unsqueeze(0), scheduler.timesteps[-1], x, return_dict=False)[0]


def decode(model, z):
    inputs = (z.bfloat16()/model.config.scaling_factor).to(memory_format=torch.channels_last)
    return model.decode(inputs, return_dict=False)[0]


class FloatConvolutionBackward(TorchDispatchMode):
    """Keep the BF16 forward and use the available CPU FP32 convolution adjoint."""
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func == torch.ops.aten.mm.default and args[0].dtype == torch.bfloat16 and not args[0].is_contiguous():
            # A column-major left operand selects a slow generic BF16 kernel on this CPU.
            return func(args[0].contiguous(), args[1], **kwargs)
        if func == torch.ops.aten.convolution_backward.default and args[0].dtype == torch.bfloat16:
            dy, inputs, weight, *options = args
            outputs = func(dy.float(), inputs.float(), weight.float(), *options, **kwargs)
            return tuple(None if g is None else g.bfloat16() for g in outputs)
        return func(*args, **kwargs)


def center_gradients(rows, model, evaluator, bank, cotangent):
    grads, diagnostics = [], []
    for i, (index, row, data) in enumerate(rows):
        row_file = cache/'gradients'/(row['filename']+'.json')
        origin = dict(id=row['id'], binding=sha(out/'binding.json'),
                      cotangent_sha256=hashlib.sha256(np.ascontiguousarray(cotangent[i]).tobytes()).hexdigest())
        if row_file.exists():
            saved = read(row_file)
            grad = np.asarray(saved['gradient'], dtype=np.float64)
            require(all(saved[k]==v for k,v in origin.items()) and grad.shape==(32,) and np.isfinite(grad).all(),
                    'Changed terminal calibration row')
            grads.append(grad)
            diagnostics.append(saved['diagnostic'])
            continue
        start = time.monotonic()
        state = native_state(index, row, data, 'native')
        _, solver, _, diff, entry, stock = state
        z = updated(state, np.zeros(32))
        require(source.tensor_sha(z[0]) == entry['latent'][stock], 'Different terminal latent')
        z.requires_grad_()
        pixels = decode(model, z)
        path = source.CACHE/row['filename']/(stock+'.png')
        with Image.open(path) as im:
            require(sha(path) == entry['png_sha256'][stock] and np.array_equal(decoded_rgb_uint8(pixels)[0], np.asarray(im)),
                    'Differentiated decoder must reproduce stock RGB exactly')
        cot = torch.from_numpy(cotangent[i:i+1]).float()
        image_grad, error = cpu_features_and_vjp(pixels.detach(), evaluator, cot, torch.from_numpy(bank[i:i+1]))
        with FloatConvolutionBackward():
            dz, = torch.autograd.grad(pixels, z, grad_outputs=image_grad)
        grad = channel_derivative(dz[0], diff, solver.sigmas[-2])
        require(torch.isfinite(grad).all() and grad.norm() > 0, 'Degenerate channel gradient')
        grads.append(grad.numpy())
        diagnostic = dict(id=row['id'], rgb_sha256=sha(path), seconds=time.monotonic()-start, **error)
        diagnostics.append(diagnostic)
        row_file.parent.mkdir(parents=True, exist_ok=True)
        store_result(row_file, dict(**origin, gradient=grad.tolist(), diagnostic=diagnostic))
        print('calibration VJP', i+1, '/', len(rows), flush=True)
    return np.stack(grads), diagnostics


def save_features(path, data):
    if path.exists():
        with np.load(path, allow_pickle=False) as old:
            require(set(data) == set(old.files) and all(np.array_equal(x, old[k]) for k,x in data.items()),
                    'Feature archive changed at '+str(path))
        return
    with tempfile.NamedTemporaryFile(dir=out, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            np.savez_compressed(stream, **data)
            stream.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


@torch.no_grad()
def render(rows, run, coef_by_arm, model, evaluator, split):
    banks, records = {}, {}
    processor = source.PixArtImageProcessor(vae_scale_factor=32)
    for arm, coef in coef_by_arm.items():
        features, items = [], []
        for index, row, data in rows:
            state = native_state(index, row, data, run)
            z = updated(state, coef)
            path = cache/split/run/arm/(row['filename']+'.png')
            receipt = path.with_suffix('.json')
            origin = dict(id=row['id'], seed=row['seed'], binding=sha(out/'binding.json'),
                          gain_sha256=hashlib.sha256(np.asarray(coef, np.float32).tobytes()).hexdigest(),
                          latent_sha256=source.tensor_sha(z[0]))
            if receipt.exists():
                old = read(receipt)
                require(path.is_file() and all(old[k] == value for k,value in origin.items())
                        and sha(path) == old['png_sha256'], 'Stale suffix PNG cache')
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                pixels = decode(model, z)
                atomic_save_png(processor.postprocess(pixels,output_type='pil')[0], path)
            feature = evaluator.fid_features([path])[0]
            item = dict(**origin, file=str(path.relative_to(ROOT)), png_sha256=sha(path),
                        feature_sha256=hashlib.sha256(feature.tobytes()).hexdigest())
            store_result(receipt, item)
            features.append(feature)
            items.append(item)
        banks[arm], records[arm] = np.stack(features), items
    return banks, records


def measured_fd(anchor, real, banks):
    values = {}
    for k, values_k in banks.items():
        bank = np.concatenate((anchor, values_k))
        value = fid_terms(bank, real)['fid']
        require(abs(value-gaussian_fid(bank, real)) < 1e-7, 'Independent image FD disagrees')
        values[k] = value
    return values


def experiment(stage):
    design = bind()
    anchor, real = scalar.reference_banks()
    evaluator = source.ImageEvaluator(device='cpu', batch_size=1)
    model = decoder_model()
    grad_path = out/'gradient.json'
    fit_path = out/'fit.json'
    with np.load(parent/'features.npz', allow_pickle=False) as controls:
        if stage in ('fit', 'run'):
            rows = scalar.load_split(design, 'fit')
            require(controls['fit_ids'].tolist() == [r['id'] for _,r,_ in rows], 'Wrong calibration rows')
            v0 = controls['fit_native_stock']
            if not grad_path.exists():
                base, cotangent = fid_cotangent(np.concatenate((anchor, v0)), real)
                require(abs(base-read(parent/'fit.json')['fit']['fd']['stock']) < 1e-7, 'Wrong FD at linearization')
                rows_grad, diagnostics = center_gradients(rows, model, evaluator, v0, cotangent[-len(v0):])
                g = rows_grad.sum(0)
                store_result(grad_path, dict(binding=sha(out/'binding.json'), base=base, per_prompt=rows_grad.tolist(),
                                             gradient=g.tolist(), diagnostics=diagnostics,
                                             halves_sign_agreement=float(np.mean(np.sign(rows_grad[:4].sum(0)) == np.sign(rows_grad[4:].sum(0))))))
            record = read(grad_path)
            require(record['binding'] == sha(out/'binding.json'), 'Gradient source changed')
            g = np.array(record['gradient'])
            moves = {f'channel_{r:g}': -r*np.sign(g) for r in RADII}
            new, records = render(rows, 'native', moves, model, evaluator, 'fit')
            banks = dict(stock=v0, scalar=controls['fit_native_grid_-0.5'], **new)
            scores = measured_fd(anchor, real, banks)
            best = min(scores, key=scores.get)
            best_channel = min(new, key=scores.get)
            save_features(out/'fit_features.npz', banks | dict(ids=controls['fit_ids']))
            store_result(fit_path, dict(binding=sha(out/'binding.json'), gradient_sha256=sha(grad_path),
                         features_sha256=sha(out/'fit_features.npz'), scores=scores, selected=best, best_channel=best_channel,
                         gains={k:v.tolist() for k,v in moves.items()}, actual_minus_stock={k:v-scores['stock'] for k,v in scores.items()},
                         linearized_changes={k:float(g @ v) for k,v in moves.items()} | dict(scalar=float(-.5*g.sum())), images=records))
        if stage == 'fit':
            return
        fit = read(fit_path)
        require(fit['binding'] == sha(out/'binding.json') and fit['gradient_sha256'] == sha(grad_path)
                and fit['features_sha256'] == sha(out/'fit_features.npz'), 'Unbound selection')
        key = fit['best_channel']
        rows = scalar.load_split(design, 'heldout')
        require(controls['heldout_ids'].tolist() == [r['id'] for _,r,_ in rows], 'Wrong test rows')
        output, arrays = {}, dict(ids=controls['heldout_ids'])
        for run in ('native', 'native_repeat'):
            new, records = render(rows, run, {key:fit['gains'][key]}, model, evaluator, 'heldout')
            banks = dict(stock=controls[f'heldout_{run}_stock'], scalar=controls[f'heldout_{run}_image_fd'], **new)
            scores = measured_fd(anchor, real, banks)
            arrays.update({run+'_'+k:v for k,v in banks.items()})
            output[run] = dict(scores=scores, selected_minus_stock=scores[fit['selected']]-scores['stock'],
                               channel_minus_stock=scores[key]-scores['stock'], channel_minus_scalar=scores[key]-scores['scalar'],
                               images=records)
        save_features(out/'heldout_features.npz', arrays)
        store_result(out/'result.json', dict(fit_sha256=sha(fit_path), features_sha256=sha(out/'heldout_features.npz'),
                                             arms=output, selection=fit['selected'], best_channel=key))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('fit', 'evaluate', 'run'))
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    with (out/'.run.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        experiment(args.stage)
