"""Enumerate BF16/E4M3 inputs and check the stored-scale kernel's E2M1 midpoint correction."""
from pathlib import Path
import json

import numpy as np

from atomic_metadata import atomic_write_text

OUT = Path(__file__).resolve().parents[2]/'results/pixart/stored_scale_encoder_v1'
CUTS = np.array([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.0], np.float64)
MAX_ULP = 4


def magnitudes(x, scale):
    """Compare to exactly representable scaled decision boundaries; an even code wins ties."""
    boundaries = CUTS * scale
    left = np.searchsorted(boundaries, x, side='left').astype(np.uint8)
    tied = (left < 7) & (x == boundaries[np.minimum(left, 6)])
    return left + ((left & 1).astype(bool) & tied)


def decode_scale(b):
    exponent, mantissa = divmod(b, 8)
    return 2.**-9 * mantissa if exponent == 0 else np.ldexp(1.+mantissa/8., exponent-7)


def measure():
    # With a finite, nonnegative scale E4M3FN, byte 0x7e represents 448 and 0x7f is NaN.
    inputs = (np.arange(0x7f80, dtype=np.uint32) << 16).view('f4')
    errors = {str(shift):0 for shift in range(-MAX_ULP, MAX_ULP+1)}
    raw_disagrees = raw_ties = midpoints = 0
    closest = float('inf')
    for word in range(1,127):
        scale = decode_scale(word)
        exact = magnitudes(inputs.astype(np.float64), scale)
        inv = np.float32(1./scale)
        as_word = int(inv.view('u4'))
        for shift in range(-MAX_ULP, MAX_ULP+1):
            # This interval contains RN and neighbours on both sides. The kernel uses GPU rcp.approx.
            rec = np.uint32(as_word+shift).view('f4')
            with np.errstate(over='ignore',under='ignore'):
                raw = inputs * rec
                rounded = raw.astype('f2').astype('f4')
            err = np.count_nonzero(magnitudes(rounded, 1.) != exact)
            errors[str(shift)] += int(err)
            if shift == 0:
                wrong = magnitudes(raw, 1.) != exact
                tie = np.isin(inputs.astype(np.float64), CUTS * scale)
                raw_disagrees += int(wrong.sum())
                raw_ties += int((wrong & tie).sum())
                midpoints += int(tie.sum())
        for cut in CUTS:
            # The next/previous BF16 word is at (at least) this distance from the midpoint,
            # in units of the corresponding one-sided FP16 ULP after normalization.
            i = int(np.searchsorted(inputs, cut*scale))
            if inputs[i] != cut*scale:
                raise ValueError('Expected an exactly representable BF16 midpoint')
            hs = np.float16(cut)
            left = cut - float(np.nextafter(hs,np.float16(-np.inf)))
            right = float(np.nextafter(hs,np.float16(np.inf))) - cut
            closest = min(closest, (cut-inputs[i-1].astype(float)/scale)/left,
                          (inputs[i+1].astype(float)/scale-cut)/right)
    if any(errors.values()) or raw_disagrees != raw_ties or raw_disagrees==0:
        raise ValueError('Stored-scale binary rounding check failed')
    return dict(input='FP32 exponent+fraction decoded from every nonnegative finite BF16 word including +0',
                scale='Every positive finite unsigned E4M3FN word 0x01..0x7e, including subnormals and 448',
                positive_input_count=len(inputs), positive_scale_count=126, pairs=len(inputs)*126, exact_e2m1_midpoints=midpoints,
                float32_rn_reciprocal_times_input_mismatches=raw_disagrees,
                mismatches_at_midpoints=raw_ties, corrected_mismatches_by_reciprocal_word_offset=errors,
                min_non_tie_neighbor_distance_fp16_ulps=float(closest),
                sign='For a nonzero stored scale, casts preserve the sign through underflow, including negative zero. '
                     'Zero stored scale explicitly returns canonical positive zero for both nibbles.',
                scope='Arithmetic test of BF16/scale -> E2M1. It does not measure the hardware reciprocal, physical '
                      'packing, kernel execution, image quality or latency. Separately bound GPU smoke required.')


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    result=measure()
    atomic_write_text(OUT/'rounding.json',json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result)
