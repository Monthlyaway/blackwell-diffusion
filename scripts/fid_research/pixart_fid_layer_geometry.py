"""Measure cancellation and split-panel agreement of blockwise derivatives of the same PixArt FID40."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import pixart_local_secant_fit as local
from pixart_gain_layer_contributions import OUT as ORIGINAL
from pixart_last_step_fit import read
from pixart_last_step_paired2000 import objhash
from pixart_terminal_gradient import digest, record
from pixart_text_kv_calibrate import LAYERS
from pixart_trajectory_panel import load

OUT = ORIGINAL.parent
SEED = 12072026
REPEATS = 512


def register(spec):
    plan = dict(source=digest(Path(__file__)), original_protocol=digest(local.parent.OUT/'protocol.json'),
        local_protocol=digest(local.OUT/'fit_protocol.json'), fit_manifest=spec['panels']['fit']['manifest'],
        repeats=REPEATS, seed=SEED, folds='For each of 512 draws choose two of four prompts in each of ten categories. '
        'Use complementary halves. Both use the fixed cotangents of the complete FID40 loss. '
        'These are splits of its contributions, not independent re-estimates of FID or 512 experiments.',
        measures='Sum all 20 step contributions per prompt and layer, reconcile with actual gain VJPs. '
        'Report per-axis |sum_layer gradient|/sum_layer |gradient|, and cosine between complementary half-sums '
        'with and without subtracting the mean across 28 layers per axis. Compare STE to local native output secant. '
        'Reconcile prompt-level contractions with the contribution of each prompt to the actual end-to-end physical '
        'FID difference from the registered feature-path integration. No layer or candidate is selected here.')
    path = OUT/'analysis_protocol.json'
    if not path.exists():
        if (local.PEER/'completion.json').exists() or (local.OUT/'fit.json').exists():
            raise ValueError('Register before the original FID40 fits are available')
        record(path, dict(registered_utc=datetime.now(timezone.utc).isoformat(), plan=plan), immutable=True)
    elif read(path)['plan'] != plan:
        raise ValueError('Layer analysis protocol changed')


def cosine(a,b):
    a,b = np.ravel(a),np.ravel(b)
    n = np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.clip(np.dot(a,b)/n,-1,1)) if n else None


def split_indices(rows):
    categories = np.asarray([r['category'] for r in rows])
    groups = [np.flatnonzero(categories==c) for c in sorted(set(categories))]
    if len(groups)!=10 or any(len(g)!=4 for g in groups):
        raise ValueError('Expected 40 category-balanced prompts')
    rng = np.random.Generator(np.random.PCG64(SEED))
    for _ in range(REPEATS):
        left = np.concatenate([rng.permutation(g)[:2] for g in groups])
        yield left, np.setdiff1d(np.arange(40),left)


def stability(x, splits):
    raw, residual = [], []
    for left,right in splits:
        a,b = x[left].sum(0), x[right].sum(0)
        raw.append(cosine(a,b))
        residual.append(cosine(a-a.mean(axis=0,keepdims=True), b-b.mean(axis=0,keepdims=True)))
    def stats(values):
        v = np.asarray([n for n in values if n is not None])
        return dict(defined=len(v),median=float(np.median(v)) if len(v) else None,
                    positive_fraction=float(np.mean(v>0)) if len(v) else None,
                    percentiles_5_95=np.percentile(v,[5,95]).tolist() if len(v) else [])
    return dict(raw=stats(raw),layer_demeaned=stats(residual))


def load_contributions(rows, mode):
    paths = []
    arrays = []
    parent_fit = read(local.PEER/'completion.json')
    fit = read(local.OUT/'fit.json') if mode=='local' else parent_fit
    for r in rows:
        name = r['filename']+'.json'
        old = read(local.PEER/'gradients'/name)
        path = (local.OUT/'gradients' if mode=='local' else ORIGINAL)/name
        row = read(path)
        if mode=='local':
            if row['id'] != r['id'] or row['run'] != fit['run'] or row['original_gradient'] != digest(local.PEER/'gradients'/name):
                raise ValueError('Local derivative uses a different row')
            item = row['layers']
            steps = row['trajectory']['per_step_gains']
        else:
            if (row['source']['id'] != r['id'] or row['source']['trace'] != old['trace']
                    or row['cotangent'] != old['cotangent'] or row['feature'] != old['feature']
                    or old['run'] != parent_fit['run'] or row['observer'] != digest(Path(__file__).with_name('pixart_gain_layer_contributions.py'))):
                raise ValueError('Original derivative uses a different trajectory or loss')
            item = row
            steps = old['trajectory_audit']['per_step_gains']
        if item['mode']!=mode or item['layers']!=list(LAYERS):
            raise ValueError('Unexpected native block order')
        x = np.asarray(item['values'],dtype=np.float64)
        if x.shape != (20,56) or not np.isfinite(x).all():
            raise ValueError('Expected 20 steps and 56 finite K/V contractions')
        x = x.reshape(20,28,2)
        # Bound on FP32 summation across the 28 contributions.
        if np.any(abs(x.sum(1)-np.asarray(steps))>2e-6*np.abs(x).sum(1)+1e-35):
            raise ValueError('Per-step contributions fail summation')
        arrays.append(x.sum(0))
        paths.append(path)
    if mode=='local' and fit['per_row_receipts'] != objhash([digest(p) for p in paths]):
        raise ValueError('Local fitting result differs from its 40 row receipts')
    return np.stack(arrays), objhash([digest(p) for p in paths])


def analyze(rows, mode):
    x, sources = load_contributions(rows, mode)
    g = x.sum(axis=0)
    tied = np.abs(g.sum(0))
    denominator = abs(g).sum(0)
    splits = list(split_indices(rows))
    result = dict(mode=mode, sources=sources, layers=list(LAYERS), manifest=digest(local.parent.OUT/'fit.json'),
                  analysis_protocol=digest(OUT/'analysis_protocol.json'),block_gradients_28_by_2=g.tolist(),
                  tied_gradient=g.sum(0).tolist(),
                  signed_sum_over_absolute_layer_sum=[float(a/b) if b else None for a,b in zip(tied,denominator)],
                  split_agreement={label:stability(values,splits) for label,values in
                                  [('K',x[:,:,:1]),('V',x[:,:,1:]),('joint',x)]})
    if mode=='local':
        baseline, _ = load_contributions(rows, 'ste')
        attr_path = OUT.parent/'trajectory_gain_slope_error_v1/result.json'
        attr = read(attr_path)
        if (attr['ids'] != [r['id'] for r in rows] or attr['parent_fit'] != digest(local.PEER/'completion.json')
                or attr['physical_fit'] != digest(local.PHYSICAL/'completion.json')):
            raise ValueError('Physical endpoint attribution is from another experiment')
        truth = np.asarray(attr['physical_attribution'])
        physical = read(local.OUT/'fit.json')['physical']
        if truth.shape!=(40,2) or not np.allclose(truth.sum(0),physical,atol=5e-4):
            raise ValueError('Actual endpoint FID attribution does not match measured physical slopes')
        result.update(local_vs_original_block_cosine=cosine(g,baseline.sum(0)),attribution_source=digest(attr_path),
                      per_prompt_cosine_to_physical={k:cosine(v.sum(1),truth) for k,v in [('ste',baseline),('local',x)]})
    record(OUT/(mode+'_geometry.json'),result,immutable=True)
    print(mode,result['signed_sum_over_absolute_layer_sum'],result['split_agreement']['joint'],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('register','ste','local'))
    stage = parser.parse_args().stage
    spec, panels = load()
    register(spec)
    if stage!='register':
        analyze(panels['fit'],stage)
