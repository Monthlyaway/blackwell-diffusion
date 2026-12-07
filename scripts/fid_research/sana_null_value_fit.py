"""Separate SANA's empty-prompt V error from its positive-token V error in the existing rank32 weights."""
import argparse
import fcntl
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

import sana_masked_kv_proposal as parent
from pixart_last_step_fit import sha_tensor
from pixart_text_kv_calibrate import save_weights
from search_fid_features import digest
from search_gains import record

OUT = parent.OUT.parent / 'null_value_fid_v1'
NAMES = tuple(name for name in parent.NAMES if name.endswith('to_v'))
ARMS = ('original', 'null', 'positive', 'both')
RIDGE = 0.05


def split_update(hidden, error, weights, branch, ridge_fraction=RIDGE):
    """Constrained positive ridge and minimum-positive-energy null correction, before deployment rounding."""
    pos = branch == 1
    neg = branch == 0
    if (not pos.any() or not neg.any() or not (pos | neg).all() or len(branch) != len(hidden)
            or len(error) != len(hidden) or weights.shape != branch.shape or not (weights > 0).all()
            or ridge_fraction <= 0):
        raise ValueError('Invalid rank calibration observations')
    h = hidden[pos].double()
    e = error[pos].double()
    w = weights[pos].double()
    w = w / w.sum()
    wn = weights[neg].double()
    wn = wn / wn.sum()
    null_hidden = wn @ hidden[neg].double()
    null_error = wn @ error[neg].double()
    hw = h * w[:, None]
    gram = h.T @ hw
    ridge = ridge_fraction * gram.diagonal().mean()
    system = gram + ridge * torch.eye(len(gram), dtype=gram.dtype)
    dual = torch.linalg.solve(system, null_hidden)
    normalization = null_hidden @ dual
    if not torch.isfinite(normalization) or normalization <= 0:
        raise ValueError('The empty prompt has no identifiable rank32 response')
    dual = dual / normalization
    unconstrained = torch.linalg.solve(system, hw.T @ e).T
    null = null_error[:, None] * dual
    positive = unconstrained - (unconstrained @ null_hidden)[:, None] * dual
    if (not torch.allclose(null @ null_hidden, null_error, atol=1e-10, rtol=1e-10)
            or (positive @ null_hidden).abs().max() > 1e-10):
        raise ValueError('Branch equality constraint failed in the FP64 fit')
    naive = null_hidden / null_hidden.square().sum()
    stats = dict(ridge=float(ridge), null_weighted_hidden_spread=float(
        (wn @ (hidden[neg].double() - null_hidden).square().sum(1)).sqrt()),
        positive_response_energy=float(dual @ gram @ dual),
        euclidean_positive_response_energy=float(naive @ gram @ naive),
        dual_squared_norm=float(dual @ dual), euclidean_dual_squared_norm=float(naive @ naive))
    return null, positive, stats


def plan(provenance):
    selection_path = parent.OUT / 'selection.json'
    selection = parent.read(selection_path)
    if selection['gains'] != [1., 0.] or selection['winner'] != 'k4_v0':
        raise ValueError('Expected frozen FID-selected K and the original V factors')
    return dict(model='SANA-1.6B', parent_selection_sha256=digest(selection_path),
                parent_packed_sha256=selection['physical_sha256'], calibration=provenance,
                layers=list(NAMES), arms=list(ARMS), ridge_fraction=RIDGE,
                driver=digest(Path(__file__)),
                observation='A single negative token has attention probability one for all queries. The previous '
                            'balanced V fit reduced negative attention output MSE by 66.60% and positive by 12.68%, '
                            'but the matched FID128 search chose zero V. Isolate the two physical directions.',
                fit='Existing SVD32 up factors only. Positive gram and target cross moment use equal prompt mass. '
                    'Fit a minimum regularized positive-response update sending the mean null hidden to its '
                    'mean teacher error, and a separate positive ridge update orthogonal to that null hidden. '
                    'Independent and combined FP64 deltas are each added to the same original up then cast to BF16.',
                diagnostics='Use all 60 previously disjoint diagnostic captions with prompt-balanced positive and '
                            'empty-token MSE. Repeated empty conditions are a single conditioning value.',
                search='Keep parent K weights and ordinary 20-step generation. Lowest measured matched FID128 '
                       'among original V, null, positive and both chooses the physical checkpoint.')


def load_directions():
    receipt = parent.read(OUT / 'fit_receipt.json')
    weights = OUT / 'values.safetensors'
    if (receipt['archive'] != digest(weights) or receipt['design'] != digest(OUT / 'fit_design.json')
            or set(receipt['layers']) != set(NAMES)):
        raise ValueError('Changed SANA V fit')
    bank = load_file(str(weights), device='cpu')
    if set(bank) != {name + '.' + arm for name in NAMES for arm in ARMS}:
        raise ValueError('Incomplete SANA V update')
    out = {}
    for name in NAMES:
        out[name] = {}
        for arm in ARMS:
            up = bank[name + '.' + arm]
            if (up.shape != parent.SHAPE or up.dtype != torch.bfloat16
                    or sha_tensor(up) != receipt['layers'][name]['sha256'][arm]):
                raise ValueError('Changed V factor at ' + name + '.' + arm)
            out[name][arm] = up
    return out


@torch.inference_mode()
def fit():
    rows, state_dir, provenance = parent.static_inputs()
    spec = plan(provenance)
    record(OUT / 'fit_design.json', spec, immutable=True)
    if (OUT / 'fit_receipt.json').is_file():
        load_directions()
        return
    layers, bank = {}, {}
    with safe_open(parent.decoder.MODEL, framework='pt', device='cpu') as teacher:
        x, population, _ = parent.captions(teacher, rows, provenance)
        weights, branches = population['fit']
        held_weights, held_branches = population['diagnostic']
        cut = len(weights)
        for name in NAMES:
            state = parent.decoder.load(state_dir / (name + '.pt'))
            weight, bias = [teacher.get_tensor(name + '.' + key).bfloat16() for key in ('weight', 'bias')]
            residual, low, target, drift = parent.decoder.project(x, state, weight, bias)
            original = state['up'].bfloat16().contiguous()
            down = (state['down'].bfloat16().double() / state['smooth'].bfloat16().double()).bfloat16()
            hidden = parent.decoder.rounded(x.float() @ down.float().T)
            if not torch.equal(hidden @ original.float().T, low):
                raise ValueError('Reconstructed low-rank matrix differs at ' + name)
            base = parent.decoder.predict(residual, low, bias, 1.)
            null, positive, stats = split_update(hidden[:cut], target[:cut].double() - base[:cut].double(),
                                                 weights, branches)
            values = dict(original=original, null=(original.double() + null).bfloat16(),
                          positive=(original.double() + positive).bfloat16(),
                          both=(original.double() + null + positive).bfloat16())
            scores = {}
            for arm, up in values.items():
                if not up.isfinite().all():
                    raise ValueError('Nonfinite BF16 fit')
                predicted = parent.decoder.predict(residual[cut:], hidden[cut:] @ up.float().T, bias, 1.)
                scores[arm] = parent.mse(target[cut:], predicted, held_weights, held_branches)
                bank[name + '.' + arm] = up.contiguous()
            layers[name] = dict(solve=stats, heldout=scores, converter_max_code_drift=drift,
                                sha256={a: sha_tensor(u) for a, u in values.items()})
            print(name, scores, flush=True)
    save_weights(OUT / 'values.safetensors', bank)
    heldout = {a: {b: sum(v['heldout'][a][b] for v in layers.values()) / len(layers)
                   for b in parent.BRANCHES} for a in ARMS}
    record(OUT / 'fit_receipt.json', dict(design=digest(OUT / 'fit_design.json'),
           archive=digest(OUT / 'values.safetensors'), layers=layers, heldout=heldout,
           fit_n=len(rows['fit']), diagnostic_n=len(rows['diagnostic']), generated_images=0), immutable=True)
    load_directions()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('fit', 'verify'))
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(3)
    with (OUT / '.fit.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.stage == 'verify' and not (OUT / 'fit_receipt.json').is_file():
            raise FileNotFoundError(OUT / 'fit_receipt.json')
        fit()
