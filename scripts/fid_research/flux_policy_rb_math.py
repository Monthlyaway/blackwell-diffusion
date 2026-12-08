"""Coordinate-conditioned Bernoulli gradient of the expected ordinary routed image-bank FID."""
import numpy as np
from scipy.special import expit

from flux_prompt_response import fit_linear, replacement_costs, response


def routed(bank, low, high, mask):
    return bank.fid(np.where(mask, high, low))


def switch_costs(bank, low, high, mask, indices=None):
    """F(1, m_-i) - F(0, m_-i), preserving every other actual generated image."""
    m = np.asarray(mask,dtype=bool)
    low,high = np.asarray(low),np.asarray(high)
    coords = np.arange(len(m)) if indices is None else np.asarray(indices,dtype=int)
    if low.shape != m.shape or high.shape != m.shape or m.ndim != 1 or len(m) < 2:
        raise ValueError('Unpaired physical endpoints')
    base = np.where(m,high,low)
    score = bank.fid(base)
    delta = []
    for i in coords:
        source = base[i]
        base[i] = low[i] if m[i] else high[i]
        other = bank.fid(base)
        delta.append(score-other if m[i] else other-score)
        base[i] = source
    return score,np.asarray(delta)


def coordinate_gradient(bank, low, high, design, weights, mask, coords):
    """Average uniformly sampled coordinates; with all coordinates only mask sampling remains."""
    p = expit(design @ weights)
    _, cost = switch_costs(bank,low,high,mask,coords)
    mult = p[coords]*(1-p[coords])*cost
    return len(p)/len(coords) * (design[coords].T @ mult)


def feature_design(text, low, high, bank, dimensions):
    """Fit PCA, standardization and the warm-start endpoint-credit direction on training rows only."""
    x = np.asarray(text,np.float64)
    center = x.mean(0)
    _,s,vt = np.linalg.svd(x-center,full_matrices=False)
    if len(s) < dimensions or s[dimensions-1] < 1e-12:
        raise ValueError('Insufficient principal directions')
    linear = (vt[:dimensions]/(s[:dimensions,None]/np.sqrt(len(x)))).T
    credit = replacement_costs(bank,low,high)[0]
    head = fit_linear(x,credit)
    negative_cost = -response(x,head)
    sd = float(negative_cost.std())
    divisor = sd if sd>1e-12 else 1.
    mapping = np.column_stack((linear,-np.asarray(head['weights'])/divisor))
    X = np.column_stack((np.ones(len(x)),(x-center)@mapping))
    initial = np.zeros(X.shape[1])
    initial[0], initial[-1] = negative_cost.mean()/divisor,1.
    if not np.allclose(X@initial,negative_cost/divisor,rtol=1e-8,atol=1e-8):
        raise ValueError('Prior endpoint logit changed')
    return X,mapping,center,initial


def optimize(bank, low, high, x, seed, *, steps=40, contexts=4, coordinates=12, dims=6, penalty=.04, rate=.06):
    X,mapping,center,initial = feature_design(x,low,high,bank,dims)
    w = initial.copy()
    m,v = np.zeros_like(w),np.zeros_like(w)
    rng = np.random.default_rng(seed)
    trace = []
    for t in range(1,steps+1):
        p = expit(X@w)
        gradient = np.zeros_like(w)
        for _ in range(contexts):
            mask = rng.random(len(p)) < p
            cols = rng.choice(len(p),size=min(coordinates,len(p)),replace=False)
            gradient += coordinate_gradient(bank,low,high,X,w,mask,cols)
        gradient = gradient/contexts + penalty*(w-initial)
        m = .9*m + .1*gradient
        v = .999*v + .001*gradient**2
        w -= rate*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
        if t in (1,10,20,30,steps):
            trace.append(dict(step=t,gradient_norm=float(np.linalg.norm(gradient)),
                              post_update_hard_fid=routed(bank,low,high,X@w>0)))
    folded = mapping@w[1:]
    head = dict(weights=folded.tolist(),intercept=float(w[0]-center@folded))
    logits = response(x,head)
    if not np.allclose(X@w,logits,atol=1e-8,rtol=1e-9):
        raise ValueError('Cannot fold PCA and prior into a linear deployed logit')
    return head,dict(initial=initial.tolist(),final=w.tolist(),trace=trace,
                     initial_probability=expit(X@initial).tolist(),final_probability=expit(logits).tolist())


def mc_expected(bank,low,high,probabilities,seed,count=128):
    common = np.random.default_rng(seed).random((count,len(low)))
    values = {k:np.asarray([routed(bank,low,high,u<p) for u in common]) for k,p in probabilities.items()}
    delta = values['learned']-values['initial']
    return dict(draws=count,seed=seed,means={k:float(v.mean()) for k,v in values.items()},
                paired_delta=float(delta.mean()),paired_mc_se=float(delta.std(ddof=1)/np.sqrt(count)))
