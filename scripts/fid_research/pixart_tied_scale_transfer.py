"""Predict native E4M3 updates on complementary image gradients when each output channel shares a step."""
import argparse
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch

from pixart_last_step_fit import read, sha_tensor
from pixart_scale_fit import OUT as SMALL
from pixart_terminal_gradient import checked_checkpoint, digest, record
from pixart_terminal_scale import step_scales

SEED = 2026120709
LARGE = SMALL.parent/'fullpanel_scale_fid400_v1'
FRACTIONS = (.01,.1,1.)


def proposals(g, lower, upper, fraction):
    # Compare the two *actual*, possibly asymmetric ULPs. Ties prefer
    # decreasing a scale. Zero and saturated sites cannot move outward.
    low = -g*lower
    high = -g*upper
    row_low, row_high = low.sum(1), high.sum(1)
    gains = np.maximum(row_low,row_high)
    count = max(1, int(len(g)*fraction))
    selected = np.argsort(-gains,kind='stable')[:count]
    selected = selected[gains[selected]>0]
    tied = np.zeros_like(g)
    tied[selected] = np.where((row_high[selected]>row_low[selected])[:,None],upper[selected],lower[selected])
    count = np.count_nonzero(tied)
    element = np.zeros_like(g)
    if count:
        gains = np.maximum(low,high).ravel()
        positions = np.argsort(-gains,kind='stable')[:count]
        positions = positions[gains[positions]>0]
        element.flat[positions] = np.where(high>low,upper,lower).ravel()[positions]
    return {'per_output':tied, 'per_microscale':element}


def run(folder):
    fit = read(folder/'fit_selection.json')
    rows = read(folder/'fit_manifest.json')
    sig = digest(folder/'design.json')
    saved = folder/'frozen_scales.safetensors'
    original = load_file(str(saved))['original_scales']
    if (digest(saved)!=fit['checkpoint_sha256'] or sha_tensor(original)!=fit['training'][0]['weight']
            or sig!=fit['design_sha256']):
        raise ValueError('Changed frozen weights or search design')
    ones = torch.ones(original.shape)
    lower,upper = [(step_scales(original,sign*ones,1.).float()-original.float()).numpy() for sign in (1.,-1.)]
    g = []
    for row in rows:
        item = checked_checkpoint(folder/'gradients'/(row['filename']+'.pt'),dict(run=sig,id=row['id'],
                                  original_scale_sha256=fit['training'][0]['weight']))
        value = item['gradient']
        if value.shape!=original.shape or not value.isfinite().all():
            raise ValueError('Corrupt physical FID gradient')
        g.append(value.numpy())
    grad = np.stack(g)
    shared = grad.sum(0,dtype=np.float64)
    # Identical sign and magnitude rule recovers the unrestricted full-panel
    # one-ULP prediction stored by the physical fitter.
    max_gain = np.maximum.reduce([-shared*lower,-shared*upper,np.zeros_like(shared)]).sum()
    if abs(max_gain+fit['training'][-1]['linear_prediction'])>1e-7:
        raise ValueError('Full-panel scale VJPs do not reconstruct their original proposal')
    cats = np.array([r['category'] for r in rows])
    groups = [np.flatnonzero(cats==k) for k in sorted(set(cats))]
    if len(groups)!=10 or any(len(v)%2 for v in groups):
        raise ValueError('Need a balanced even split of each category')
    rng = np.random.default_rng(SEED)
    draws = []
    for rep in range(32):
        ix = np.concatenate([rng.permutation(v)[:len(v)//2] for v in groups])
        first = grad[ix].sum(0,dtype=np.float64)
        for swap,(training,test) in enumerate([(first,shared-first),(shared-first,first)]):
            for f in FRACTIONS:
                for label,move in proposals(training,lower,upper,f).items():
                    draws.append(dict(repeat=rep,swapped=swap,fraction=f,mode=label,
                        changed=int(np.count_nonzero(move)), training_decrease=float(-np.vdot(training,move)),
                        opposite_decrease=float(-np.vdot(test,move)),squared_scale_move=float(np.vdot(move,move))))
    summary = {}
    for f in FRACTIONS:
        by_mode = {}
        for k in ('per_output','per_microscale'):
            obs = [s for s in draws if s['fraction']==f and s['mode']==k]
            val = np.array([s['opposite_decrease'] for s in obs])
            by_mode[k] = dict(positive_fraction=float(np.mean(val>0)),mean_decrease=float(val.mean()),
                median_train_decrease=float(np.median([s['training_decrease'] for s in obs])),
                count_min_max=[min(s['changed'] for s in obs),max(s['changed'] for s in obs)])
        summary[str(f)] = by_mode
    record(folder/'tied_scale_transfer.json',dict(source_sha256=digest(Path(__file__)),fit_sha256=digest(folder/'fit_selection.json'),
        manifest_sha256=digest(folder/'fit_manifest.json'),full_unrestricted_prediction=-max_gain,
        seed=SEED,results=summary,draws=draws,
        scope='32 balanced complementary image splits, evaluated in both directions. Each output channel '
              'shares one sign across its 288 group scales. Physical E4M3 lower/upper neighbors follow '
              'the native fitter. The elementwise comparator matches the number of changed scale bytes '
              'up to available positive-gain coordinates. Both use the same full-panel clean FID '
              'cotangents and holdout halves of its VJP sum. These are linear predictions sharing '
              'feature-level supervision, not realized FID on independent prompts.'),immutable=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--panel',type=int,choices=(100,400),default=100)
    torch.set_num_threads(2)
    run(SMALL if p.parse_args().panel==100 else LARGE)
