"""Compare flattened and mask-aware PixArt text sampling with 13 positions per training prompt."""
from pathlib import Path
import numpy as np
from safetensors import safe_open
import torch
from torch.nn import functional as F

from pixart_text_kv_calibrate import LAYERS, OUT as FIT, embedding, solve_update
from pixart_text_kv_learning_curve import data, increments, test_curve
from pixart_text_kv_mask import STATE, digest, evaluate_up, expand_state, load, projected, read, record, rounded


OUT = FIT.parents[1] / 'text_kv_mask_diagnostic_v1' / 'matched_budget250.json'
ARMS = ('uniform', 'mask_same_allocation', 'mask_reallocated')


def pick(values, n):
    return values[torch.linspace(0, len(values)-1, n).long()]


def samples(model, rows, spec):
    with safe_open(model, framework='pt') as f:
        params = [f.get_tensor('caption_projection.'+k).bfloat16() for k in
                  ('linear_1.weight','linear_1.bias','linear_2.weight','linear_2.bias')]
    uniform = torch.linspace(0,599,13).long()
    nneg = int((uniform < 300).sum())
    result = {arm:[] for arm in ARMS}
    counts = []
    for row in rows:
        x, mask = embedding(row, spec['encoder_sha256'])
        null = torch.nonzero(mask[0], as_tuple=True)[0]
        pos = 300 + torch.nonzero(mask[1], as_tuple=True)[0]
        if len(null) != 1 or null[0] != 0:
            raise ValueError('Unexpected null prompt token mask')
        ix = dict(uniform=uniform, mask_same_allocation=torch.cat((null.repeat(nneg), pick(pos,13-nneg))),
                  mask_reallocated=torch.cat((null,pick(pos,12))))
        support = torch.cat(list(ix.values())).unique(sorted=True)
        y = F.linear(F.gelu(F.linear(x.flatten(0,1)[support], *params[:2]), approximate='tanh'), *params[2:])
        counts.append({arm:[int(mask.flatten()[indices[indices < 300]].sum()),
                            int(mask.flatten()[indices[indices >= 300]].sum()),
                            len(torch.unique(indices[indices >= 300]))] for arm,indices in ix.items()})
        for arm,indices in ix.items():
            result[arm].append(y[torch.searchsorted(support,indices)])
    points = {}
    for arm,x in result.items():
        k = 1 if arm == 'mask_reallocated' else nneg
        w = torch.tensor([.5/k]*k + [.5/(13-k)]*(13-k),dtype=torch.float64).repeat(len(rows))
        points[arm] = torch.cat(x),w
    return points,counts


def fit(part, weight, cap, state, original):
    gram = torch.zeros((32,32),dtype=torch.float64)
    cross = torch.zeros((1152,32),dtype=torch.float64)
    for sl in increments(0,len(part)):
        mat = projected(part[sl], cap, state)
        res = mat[-1].double() - evaluate_up(mat,original).double()
        h = mat[1].double()
        hw = h * weight[sl,None]
        gram.addmm_(h.T,hw)
        cross.addmm_(res.T,hw)
    scale = weight.sum()
    return solve_update(gram/scale,cross/scale,original)[0].float()


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    spec,model,rows,packed,_ = data()
    xs,counts = samples(model,rows['fit'],spec)
    layers = {}
    with safe_open(model,framework='pt') as f:
        for name in LAYERS:
            path = STATE / (name+'.pt')
            if digest(path) != spec['state_layer_hashes'][name]:
                raise ValueError('Wrong native weight')
            state = expand_state(load(path))
            original = rounded(state['up'])
            cap = {k:f.get_tensor(name+'.'+k).bfloat16() for k in ('weight','bias')}
            weights = {'svd32':original, **{arm:fit(x,w,cap,state,original) for arm,(x,w) in xs.items()}}
            mse = test_curve(packed['diagnostic'],cap,state,weights)
            layers[name] = {k:v.tolist() for k,v in mse.items()}
    summary = {}
    for family in ('k','v'):
        subset = [v for k,v in layers.items() if k.endswith('to_'+family)]
        summary[family] = {arm:np.mean([s[arm] for s in subset],axis=(0,1)).tolist() for arm in ('svd32',*ARMS)}
    result = dict(implementation_sha256=digest(Path(__file__)), fit_protocol_sha256=digest(FIT/'protocol.json'),
                  proxy_sha256=digest(Path(__file__).with_name('pixart_text_kv_mask.py')),
                  prior_curve_sha256=digest(Path(__file__).with_name('pixart_text_kv_learning_curve.py')),
                  active_counts_by_prompt=counts, mean_mse_negative_positive=summary, per_block_prompt_mse=layers,
                  scope='CPU decoded NVFP4 and BF16 up rounding. Same 250 training prompts and 60 independent diagnostic prompts. '
                        'Exactly 13 sampled slots on every prompt. Every prompt and CFG branch has equal total weight. Uniform samples '
                        'the original positions in the flattened 600 tokens. Mask-same retains exactly the same branch counts, with the '
                        'single valid null repeated and positive positions spread over the valid range. Mask-reallocated uses one null '
                        'slot and 12 valid positive slots. Short prompts can repeat valid tokens. Held-out MSE uses all active tokens.')
    record(OUT,result,immutable=True)
    print(summary)


if __name__ == '__main__':
    main()
