"""Propose a physical step using the empirical image-feature chord of two measured endpoints."""
import heapq
import numpy as np
import torch


def interpolate_head(stock, full, alpha):
    if not 0 <= alpha <= 1 or any(x.dtype!=torch.bfloat16 for x in (stock,full)) or stock.shape!=full.shape:
        raise ValueError('Expected aligned BF16 weights and an interpolation coefficient in [0,1]')
    return (stock.double()+alpha*(full.double()-stock.double())).bfloat16()


def chord_minimum(stock, full, real, *, tolerance=1e-6):
    """Globally bracket the minimum FD along the linear feature chord to a score tolerance."""
    x, y, r = (np.asarray(z, dtype=np.float64) for z in (stock,full,real))
    if (x.ndim!=2 or y.shape!=x.shape or r.ndim!=2 or x.shape[1]!=r.shape[1]
            or min(len(x),len(r))<2 or not all(np.isfinite(z).all() for z in (x,y,r)) or not tolerance>0):
        raise ValueError('Invalid feature matrices or tolerance')
    shift = y-x
    mu = x.mean(0) - r.mean(0)
    md = shift.mean(0)
    xc = (x-x.mean(0))/np.sqrt(len(x)-1)
    dc = (shift-md)/np.sqrt(len(x)-1)
    rc = (r-r.mean(0))/np.sqrt(len(r)-1)
    a, b = xc@rc.T, dc@rc.T
    q0 = np.vdot(mu,mu) + np.vdot(xc,xc) + np.vdot(rc,rc)
    q1 = 2*(np.vdot(mu,md)+np.vdot(xc,dc))
    q2 = np.vdot(md,md)+np.vdot(dc,dc)

    values = {}
    def score(t):
        if t not in values:
            trace = np.linalg.svd(a+t*b,compute_uv=False).sum()
            values[t] = float(q0 + t*(q1+t*q2) - 2*trace)
        return values[t]

    def interval(lo, hi):
        # Convexity bounds the nuclear norm above by its endpoint chord.
        # The quadratic part falls below its own chord by q2*(t-lo)*(hi-t).
        width = hi-lo
        slope = (score(hi)-score(lo))/width
        t = np.clip((lo+hi)/2-slope/(2*q2), lo, hi) if q2>0 else lo
        lower = score(lo)+(t-lo)*slope-q2*(t-lo)*(hi-t)
        return float(lower), lo, hi

    for alpha in (0.,.5,1.):
        score(alpha)
    active = [interval(0.,.5),interval(.5,1.)]
    heapq.heapify(active)
    while min(values.values())-active[0][0] > tolerance:
        _,lo,hi=heapq.heappop(active)
        mid=(lo+hi)/2
        if mid in (lo,hi):
            raise ArithmeticError('Feature-chord score tolerance exceeds floating-point precision')
        heapq.heappush(active,interval(lo,mid))
        heapq.heappush(active,interval(mid,hi))
    alpha = min(values, key=lambda t:(values[t],t))
    return dict(alpha=alpha, score=score(alpha), lower_bound=active[0][0],
                half_score=values[.5], stock_score=values[0.], full_score=values[1.],
                evaluations=len(values), tolerance=tolerance)
