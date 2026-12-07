"""FID of per-pass Gaussian moments for two generations on the same prompt panel."""
import numpy as np


def score_passes(x1, x2, y):
    """Return the two FIDs, their mean A, averaged-moment FID B, and the Jensen terms.

    All three inputs have shape (n, d) on the registered panel. For the mixture
    covariance (C1+C2)/2, a factor is the vertical stack of the two individually
    centered sample factors divided by sqrt(2). The cross-root trace in Gaussian
    FID is the nuclear norm of its product with the reference factor transpose.
    """
    banks = [np.asarray(x) for x in (x1, x2, y)]
    shape = banks[0].shape
    if len(shape) != 2 or shape[0] < 2 or shape[1] == 0 or any(b.shape != shape for b in banks):
        raise ValueError('Expected three matched n-by-d feature matrices with n >= 2 and d >= 1')
    if any(b.dtype.kind not in 'iuf' or not np.isfinite(b).all() for b in banks):
        raise ValueError('Expected finite real-valued image features')
    x1, x2, y = (b.astype(np.float64, copy=False) for b in banks)
    scale = np.sqrt(shape[0] - 1)

    with np.errstate(over='raise', invalid='raise'):
        my = y.mean(axis=0)
        reference = (y - my) / scale
        trace_y = np.vdot(reference, reference)

        def terms(x):
            mx = x.mean(axis=0)
            factor = (x - mx) / scale
            gram = factor @ reference.T
            root = np.linalg.svd(gram, compute_uv=False).sum()
            trace = np.vdot(factor, factor)
            offset = mx - my
            distance = np.vdot(offset, offset) + trace + trace_y - 2 * root
            return offset, trace, gram, root, distance

        d1, trace1, gram1, root1, f1 = terms(x1)
        if np.array_equal(x1, x2):
            f2, moment_fid, mean_gap, covariance_gap = f1, f1, 0.0, 0.0
            trace2 = trace1
        else:
            d2, trace2, gram2, root2, f2 = terms(x2)
            cross = np.concatenate((gram1, gram2), axis=0) / np.sqrt(2)
            root_mix = np.linalg.svd(cross, compute_uv=False).sum()
            d_mean = (d1 + d2) * 0.5
            moment_fid = np.vdot(d_mean, d_mean) + (trace1 + trace2) * 0.5 + trace_y - 2 * root_mix
            half_difference = (d1 - d2) * 0.5
            mean_gap = np.vdot(half_difference, half_difference)
            covariance_gap = 2 * root_mix - (root1 + root2)

        mean_fid = 0.5 * f1 + 0.5 * f2
        gap = mean_fid - moment_fid
        values = [f1, f2, mean_fid, moment_fid, mean_gap, covariance_gap, gap]
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite Gaussian distance or Jensen decomposition')
        # Trace subtraction can lose absolute precision when the distances are tiny.
        tolerance = 1e-10 * max(1.0, trace1, trace2, trace_y, abs(f1), abs(f2), abs(moment_fid))
        if min(values) < -tolerance or abs(gap - mean_gap - covariance_gap) > tolerance:
            raise ValueError('Gaussian distances or Jensen decomposition exceed numerical tolerance')

    return dict(pass_fids=[float(f1), float(f2)], mean_fid=float(mean_fid),
                moment_fid=float(moment_fid), jensen_gap=float(gap),
                mean_gap=float(mean_gap), covariance_gap=float(covariance_gap))
