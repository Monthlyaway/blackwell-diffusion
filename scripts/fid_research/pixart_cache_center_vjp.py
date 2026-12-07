"""Passively archive exact image-side VJPs returned to the unmodified PixArt FID40 fit."""
from functools import wraps
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from unittest.mock import patch

import torch

from pixart_last_step_fit import read, sha_tensor
from pixart_terminal_gradient import digest, load_tensors
from pixart_trajectory_panel import OUT as PARENT

CACHE = PARENT.parent / 'trajectory_local_kv_secant_v1/image_cotangents'


def _tensor(value, dtype, shape):
    t = torch.as_tensor(value).detach()
    if t.device.type != 'cpu' or t.dtype != dtype or t.shape != shape or not t.isfinite().all():
        raise ValueError(f'Expected a finite CPU {dtype} tensor of shape {shape}')
    return t


def _latent(value):
    if value.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError('Expected original BF16 or FP32 final latent')
    return _tensor(value, value.dtype, (1,4,128,128))


def _stem(png):
    p = Path(png)
    if p.resolve() != (PARENT/'fit/images'/(p.stem+'.png')).resolve():
        raise ValueError('Image VJP archive accepts only PNGs from its registered parent fit')
    return p.stem


def _source(stem):
    if Path(stem).name != stem or stem in ('', '.', '..'):
        raise ValueError('Invalid parent row filename')
    folder = PARENT/'fit'
    run = read(folder/'execution.json')
    receipt = read(folder/'rows'/(stem+'.json'))
    rows = read(PARENT/'fit.json')
    row, = (r for r in rows if r['filename'] == stem)
    if (run['mode'] != 'fit' or run['rows'] != [r['id'] for r in rows] or len(rows) != 40
            or receipt['id'] != row['id'] or receipt['seed'] != row['seed']
            or run['impl'] != digest(PARENT/'implementation.json') or receipt['run'] != digest(folder/'execution.json')
            or receipt['trace'] != digest(folder/'captures'/(stem+'.pt'))
            or receipt['png'] != digest(folder/'images'/(stem+'.png'))):
        raise ValueError('Center VJP parent execution, trace or image differs')
    return dict(**receipt, center_features_receipt=digest(PARENT/'fit_center_features.json'),
                parent_implementation=run['impl'], observer=digest(Path(__file__)))


def _validate(data, source):
    if data['source'] != source:
        raise ValueError('Image cotangent archive belongs to a different source')
    dx = _tensor(data['dx'], torch.float32, (1,4,128,128))
    cot = _tensor(data['feature_cotangent'], torch.float64, (2048,))
    if (data['dx_sha256'] != sha_tensor(dx) or data['cotangent'] != sha_tensor(cot)
            or data['image_audit'].get('exact_rgb') is not True):
        raise ValueError('Corrupt image cotangent archive')
    return dx, cot.numpy(), data['image_audit']


def _record(png, final_latent, feature, cotangent, dx, audit):
    stem = _stem(png)
    source = _source(stem)
    cot = _tensor(cotangent, torch.float64, (2048,))
    dx = _tensor(dx, torch.float32, (1,4,128,128))
    data = dict(source=source, dx=dx, feature_cotangent=cot, image_audit=audit,
                dx_sha256=sha_tensor(dx), cotangent=sha_tensor(cot), feature=sha_tensor(_tensor(feature, torch.float32, (2048,))),
                latent=sha_tensor(_latent(final_latent)), latent_dtype=str(final_latent.dtype))
    _validate(data, source)
    path = CACHE/(stem+'.pt')
    CACHE.mkdir(exist_ok=True, parents=True)
    # A retry may have already published an image cotangent before the outer trajectory completed.
    # Link the complete temporary file exactly once; retain (and verify) any earlier observation.
    if not path.exists():
        with NamedTemporaryFile(dir=CACHE, delete=False) as handle:
            tmp = Path(handle.name)
            try:
                torch.save(data, handle)
                handle.close()
                try:
                    os.link(tmp, path)
                except FileExistsError:
                    pass
            finally:
                tmp.unlink(missing_ok=True)
    previous = load_tensors(path)
    _validate(previous, source)
    if any(previous[k] != v for k, v in data.items() if k not in ('dx', 'feature_cotangent')):
        raise ValueError('Original image VJP changed on retry')


def _read(stem):
    if Path(stem).name != stem or not stem or stem in ('.', '..'):
        raise ValueError('Invalid center VJP filename')
    path = CACHE/(stem+'.pt')
    if not path.is_file():
        return None
    source = _source(stem)
    data = load_tensors(path)
    _validate(data, source)
    actual = read(PARENT/'fit/gradients'/(stem+'.json'))
    if (any(actual[k] != source[k] for k in ('run', 'id', 'trace', 'png'))
            or any(actual[k] != data[k] for k in ('feature', 'cotangent', 'image_audit'))):
        raise ValueError('Image cotangent archive disagrees with the recorded original gradient')
    return data


def read_feature_cotangent(stem):
    """Return the FP64 feature seed authenticated against the parent row, or None for an absent archive."""
    data = _read(stem)
    return None if data is None else data['feature_cotangent'].numpy()


def read_center_vjp(png, final_latent, feature, cotangent=None):
    """Return (FP32 CPU dx, FP64 numpy feature seed, original audit) or None if absent."""
    data = _read(_stem(png))
    if data is None:
        return None
    if (data['latent_dtype'] != str(final_latent.dtype) or data['latent'] != sha_tensor(_latent(final_latent))
            or data['feature'] != sha_tensor(_tensor(feature, torch.float32, (2048,)))
            or (cotangent is not None and data['cotangent'] != sha_tensor(_tensor(cotangent, torch.float64, (2048,))))):
        raise ValueError('Caller supplied a different center latent, feature or feature cotangent')
    return data['dx'], data['feature_cotangent'].numpy(), data['image_audit']


def observer(original):
    @wraps(original)
    def observe(pipe, gpu_evaluator, cpu_evaluator, final_latent, png_path, expected_feature, cotangent):
        answer = original(pipe, gpu_evaluator, cpu_evaluator, final_latent, png_path, expected_feature, cotangent)
        _record(png_path, final_latent, expected_feature, cotangent, *answer)
        return answer
    return observe


if __name__ == '__main__':
    import pixart_trajectory_gain as parent
    import pixart_trajectory_metric as metric
    if sys.argv[1:] != ['fit']:
        raise SystemExit('usage: pixart_cache_center_vjp.py fit')
    with patch.object(metric, 'latent_cotangent', observer(metric.latent_cotangent)):
        parent.main()
