"""Lossless NVFP4 state storage; ordinary tensors after loading, no custom pickle."""
from pathlib import Path
import torch


def _decode(nibbles, scales, global_scale, shape, floor):
    effective = (scales.float() * global_scale.float()).clamp_min(floor)
    encoded = torch.stack((nibbles & 15, nibbles >> 4), dim=-1).reshape(*shape)
    levels = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.],
                          device=nibbles.device, dtype=torch.float32)
    return (levels[encoded.long()].reshape(*scales.shape, 16) * effective[..., None]).reshape(*shape)


def compact_state(state):
    """Pack legal residual values, refusing any change to float32 numerics."""
    if 'residual_storage' in state:
        raise ValueError('State is already compact')
    values, scales, outer = state['residual'], state['scales'], state['global_scale']
    if values.dtype != torch.float32 or values.ndim != 2 or values.shape[1] % 16:
        raise ValueError('Compact artifacts require float32 [out,in%16==0] residuals')
    scales = scales.reshape(values.shape[0], -1)
    if not torch.equal(scales, scales.to(torch.float8_e4m3fn).float()):
        raise ValueError('Scales are not exact E4M3 values')
    effective = (scales.float() * outer.float()).clamp_min(1e-30)
    raw = values.reshape(*scales.shape, 16) / effective[..., None]
    a = raw.abs()
    code = ((a > .25).to(torch.uint8) + (a >= .75).to(torch.uint8) + (a > 1.25).to(torch.uint8)
            + (a >= 1.75).to(torch.uint8) + (a > 2.5).to(torch.uint8)
            + (a >= 3.5).to(torch.uint8) + (a > 5).to(torch.uint8))
    code |= torch.signbit(values.reshape_as(code)).to(torch.uint8) << 3
    code = code.reshape(values.shape)
    packed = code[:, ::2] | (code[:, 1::2] << 4)
    for floor in (1e-30, 0.):
        restored = _decode(packed, scales, outer, list(values.shape), floor)
        if torch.equal(restored, values):
            break
    else:
        raise ValueError('Residual cannot be represented losslessly by its saved NVFP4 scales')
    result = dict(state)
    result.pop('residual')
    result['residual_nibbles'] = packed.contiguous()
    result['scales'] = scales.to(torch.float8_e4m3fn)
    result['residual_storage'] = {'format': 'nvfp4_e2m1_packed_v1', 'shape': list(values.shape),
                                'scale_floor': floor, 'decoded_dtype': 'float32',
                                'exact_float32_roundtrip': True,
                                'order': 'low nibble first, sign bit 3, magnitude 0,.5,1,1.5,2,3,4,6'}
    return result


def expand_state(state):
    if 'residual_storage' not in state:
        return state
    storage = state['residual_storage']
    if storage['format'] != 'nvfp4_e2m1_packed_v1':
        raise ValueError('Unknown compact calibration state format')
    result = dict(state)
    result['scales'] = result['scales'].float()
    result['residual'] = _decode(result.pop('residual_nibbles'), result['scales'], result['global_scale'],
                                 storage['shape'], storage['scale_floor'])
    result.pop('residual_storage')
    return result


def load_state(path, map_location='cpu'):
    return expand_state(torch.load(Path(path), map_location=map_location, weights_only=True))
