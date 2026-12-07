"""Fit SANA's 20 text-key up factors on within-caption differences between active keys."""
import argparse
import fcntl
import inspect
from pathlib import Path

import torch
from diffusers.models.transformers.sana_transformer import SanaTransformer2DModel, SanaAttnProcessor2_0
from safetensors import safe_open
from safetensors.torch import load_file

import sana_masked_kv_proposal as parent
from pixart_last_step_fit import sha_tensor
from pixart_text_kv_calibrate import save_weights, solve_update
from search_fid_features import digest
from search_gains import record

OUT = parent.OUT.parent / 'centered_key_fid_v1'
RECEIPT = OUT / 'fit_receipt.json'
ARCHIVE = OUT / 'centered_keys.safetensors'
NAMES = tuple(n for n in parent.NAMES if n.endswith('to_k'))
ARMS = ('original','joint','centered')


def within_prompt(values, counts):
    """Center positive tokens for each prompt. Return per-token weights giving each prompt equal mass."""
    if values.ndim != 2 or not counts or sum(n+p for n,p in counts) != len(values):
        raise ValueError('Prompt spans do not match token matrix')
    result, weights = [], []
    start = 0
    for neg, pos in counts:
        if neg != 1 or pos <= 0:
            raise ValueError('Expected one empty-negative token and nonempty conditional text')
        active = values[start+neg:start+neg+pos].double()
        result.append(active - active.mean(0))
        weights.append(torch.full((pos,), 1/(pos*len(counts)), dtype=torch.float64))
        start += neg + pos
    return torch.cat(result), torch.cat(weights)


def metrics(error, counts):
    centered, w = within_prompt(error, counts)
    scores = centered.square().mean(1)
    start = 0
    by_prompt = []
    for _, n in counts:
        by_prompt.append(float(scores[start:start+n].mean()))
        start += n
    return dict(centered_positive_mse=float(w @ scores), by_prompt=by_prompt)


def proposal(hidden, error, counts, original):
    h, weights = within_prompt(hidden, counts)
    e, _ = within_prompt(error, counts)
    weighted = h * weights[:, None]
    return solve_update(h.T @ weighted, e.T @ weighted, original)


def context():
    rows, states, source = parent.static_inputs()
    receipt = parent.read(parent.OUT / 'calibration_receipt.json')
    if any(receipt[k] != v for k,v in source.items()):
        raise ValueError('Parent calibration provenance changed')
    cfg = parent.read(parent.decoder.MODEL.with_name('config.json'))
    default = inspect.signature(SanaTransformer2DModel.__init__).parameters['qk_norm'].default
    if (cfg.get('qk_norm', default) is not None or cfg['num_cross_attention_heads'] != 20 or
            cfg['cross_attention_head_dim'] != 112 or cfg['num_layers'] != 20):
        raise ValueError('Expected unnormalized keys and 20 cross-attention heads')
    plan = dict(parent_calibration=digest(parent.OUT/'calibration_receipt.json'), parent_design=source['design_sha256'],
                parent_safetensors=digest(parent.OUT/'proposals.safetensors'), source_config=source['source_config_sha256'],
                fit_manifest=source['fit_manifest_sha256'], diagnostic_manifest=source['diagnostic_manifest_sha256'],
                code=digest(Path(__file__)), diffusers_sana=digest(Path(inspect.getsourcefile(SanaAttnProcessor2_0))),
                scope='20 native text-key logical BF16 up matrices [2240,32]. Value factors inherited from the parent.',
                objective='Weighted least squares for teacher minus decoded original key error after subtracting each '
                          'positive prompt mean from both the error and the low-rank hidden. Equal prompt mass; '
                          'ridge 0.05 times the centered mean Gram diagonal. One-token negative keys have zero weight. '
                          'FP64 solve followed by BF16 deployment rounding. No constraint on per-prompt mean key error.',
                image_supervision='FID on full images selects the amplitude. Centered MSE is only a diagnostic.')
    return rows,states,source,plan


def load_proposals():
    receipt = parent.read(RECEIPT)
    if (receipt['weights_sha256'] != digest(ARCHIVE) or receipt['plan'] != digest(OUT/'fit_design.json') or
            receipt['parent_sha256'] != digest(parent.OUT/'calibration_receipt.json')):
        raise ValueError('Centered key bank changed')
    original = parent.load_proposals()
    keys = load_file(str(ARCHIVE), device='cpu')
    if set(keys) != set(NAMES):
        raise ValueError('Incomplete centered key set')
    for name,k in keys.items():
        if (k.shape != parent.SHAPE or k.dtype != torch.bfloat16 or not torch.isfinite(k).all() or
                sha_tensor(k) != receipt['layers'][name]['sha256']):
            raise ValueError('Invalid centered key tensor at ' + name)
        original[name] = (original[name][0], k)
    return original


@torch.inference_mode()
def fit():
    rows, state_dir, source, plan = context()
    record(OUT/'fit_design.json', plan, immutable=True)
    if RECEIPT.exists():
        load_proposals()
        return
    calibrated = parent.load_proposals()
    bank, layers = {}, {}
    with safe_open(parent.decoder.MODEL, framework='pt', device='cpu') as teacher:
        x, _, counts = parent.captions(teacher, rows, source)
        cut = sum(n+p for n,p in counts['fit'])
        for name in NAMES:
            state = parent.decoder.load(state_dir / (name+'.pt'))
            old, joint = calibrated[name]
            if not torch.equal(old, state['up'].bfloat16()):
                raise ValueError('Original up differs from authenticated state at '+name)
            weight, bias = [teacher.get_tensor(name+'.'+field).bfloat16() for field in ('weight','bias')]
            residual, low, target, _ = parent.decoder.project(x, state, weight, bias)
            down = (state['down'].bfloat16().double() / state['smooth'].bfloat16().double()).bfloat16()
            hid = parent.decoder.rounded(x.float() @ down.float().T)
            if not torch.equal(hid @ old.float().T, low):
                raise ValueError('Decoded low-rank hidden mismatch at '+name)
            y = parent.decoder.predict(residual, low, bias, 1.)
            key, lam = proposal(hid[:cut], (target-y)[:cut], counts['fit'], old)
            bank[name] = key
            diagnostic = {}
            for arm, up in zip(ARMS, (old,joint,key), strict=True):
                actual = parent.decoder.predict(residual[cut:], hid[cut:] @ up.float().T, bias, 1.)
                diagnostic[arm] = metrics(target[cut:] - actual, counts['diagnostic'])
            layers[name] = dict(sha256=sha_tensor(key), ridge=lam, diagnostic=diagnostic)
            print(name, {a: diagnostic[a]['centered_positive_mse'] for a in ARMS}, flush=True)
    save_weights(ARCHIVE, bank)
    summary = {arm: sum(l['diagnostic'][arm]['centered_positive_mse'] for l in layers.values())/len(layers) for arm in ARMS}
    record(RECEIPT, dict(plan=digest(OUT/'fit_design.json'), parent_sha256=plan['parent_calibration'],
                         weights_sha256=digest(ARCHIVE), layers=layers, diagnostic_mean=summary,
                         fit_count=len(rows['fit']), diagnostic_count=len(rows['diagnostic']), new_images=0),
           immutable=True)
    load_proposals()
    print(summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['fit','verify'])
    args = parser.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'.fit.lock').open('a+b') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == 'verify' and not RECEIPT.exists():
            raise FileNotFoundError(RECEIPT)
        fit()
