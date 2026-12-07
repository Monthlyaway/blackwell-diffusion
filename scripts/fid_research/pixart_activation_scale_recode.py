"""Measure two E2M1 encoding rules at identical physical E4M3 scales on PixArt image activations."""
from collections import defaultdict
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch
from torch.nn.functional import linear

from blackwell_quant.artifacts import expand_state
from blackwell_quant.quantizer import nvfp4
import pixart_rank32_atomic_lattice as archive

ROOT, CAL = archive.ROOT, archive.CAL
OUT = ROOT / 'results/pixart/activation_scale_recode_v1'
INPUTS = ROOT / 'results/pixart/rank32_atomic_lattice_full_v1'
TEACHER = ROOT / 'artifacts/models/pixart/transformer/diffusion_pytorch_model.safetensors'
KERNEL = ROOT / 'vendor/nunchaku/src/kernels/zgemm/gemm_w4a4.cuh'
STEPS = [0, 6, 13, 19]
require, read, digest, freeze = archive.require, archive.read, archive.sha, archive.freeze
FIELDS = ('activation_stock', 'activation_recoded', 'activation_projected_stock', 'activation_projected_recoded',
          'output_stock', 'output_recoded', 'moved_squared', 'stock_error_dot_move', 'target_squared')


def design():
    audit = read(archive.AUDIT)
    scope = read(INPUTS / 'design.json')
    layers = [name for name in audit['layers'] if not ('.attn2.to_k' in name or '.attn2.to_v' in name)]
    require(len(layers) == 224 and digest(TEACHER) == audit['model_sha256']
            and len(set(scope['ids']['train'] + scope['ids']['heldout'])) == 16, 'Unexpected PixArt sources')
    sources = [Path(__file__), Path(archive.__file__), ROOT/'src/blackwell_quant/quantizer.py',
               ROOT/'src/blackwell_quant/artifacts.py', KERNEL, INPUTS/'design.json', INPUTS/'results.json', archive.AUDIT]
    spec = dict(layers=layers, input_manifest=digest(INPUTS/'design.json'), ids=scope['ids'],
                steps_zero_based=STEPS, rows_of_13=scope['sampling']['rows_of_13'], teacher=digest(TEACHER),
                files={str(p.relative_to(ROOT)):digest(p) for p in sources},
                comparison='Original E2M1 assignment uses unrounded block maximum divided by 6; recode assigns '
                'the nearest E2M1 value under the same rounded E4M3 microscale used in the NVFP4 GEMM. '
                'Nearest-even ties. CPU mathematical encoder with full division, not approximate PTX rcp.',
                coverage='Image-token projections only. Existing uniformly sampled text K/V rows do not cover valid '
                'positive tokens reliably. Each layer uses 8 trajectories per split, 4 calls, two positions per CFG branch per call.',
                output='FP32 reference GEMMs with physical residual bytes, BF16 smoothed inputs, down/up/bias words '
                'and intermediate BF16 rounding. Teacher is CPU BF16 dense linear on identical captured BF16 input. '
                'This is same-input replay on BF16 trajectories, no closed-loop quantized image generation.',
                selection='Freeze the set of layer families with strictly lower train total output SSE. '
                'Measure the train-chosen family set, all eight families, and the unchanged comparator on held-out rows. '
                'A later deployment choice needs full-image FID; local results only nominate physical encoders.')
    freeze(OUT/'design.json', spec)
    return audit, scope, spec


def physical_weight(state):
    # The original packed residual decodes with the physical FP8 scales and FP32 tensor scale.
    # expand_state also handles a small software scale floor for zero blocks. At stored zero
    # scale the native GEMM contributes exactly zero.
    weight = expand_state(state)['residual'].reshape(*state['scales'].shape,16).clone()
    zero = state['scales'].float() == 0
    weight.masked_fill_(zero.unsqueeze(-1), 0.)
    return weight.reshape(state['up'].shape[0], -1)


def compare(x, state, weight, bias):
    raw = x.float()
    smooth = state['smooth'].bfloat16()
    down = (state['down'].bfloat16().double()/smooth.double()).bfloat16().float()
    up = state['up'].bfloat16().float()
    residual = physical_weight(state)
    activation = (raw / smooth.float()).bfloat16().float()
    banks = [nvfp4(activation, outer='unit', round_scale_first=rounded, return_metadata=True) for rounded in (False, True)]
    old, new = banks
    require(torch.equal(old.block_scale.view(torch.uint8), new.block_scale.view(torch.uint8)), 'E4M3 bytes changed')
    e0 = old.values - activation
    e1 = new.values - activation
    require(torch.all(e1.abs() <= e0.abs() + 1e-7*activation.abs()), 'Recode moved away from the nearest representable word')
    lowrank = (raw @ down.T).bfloat16().float() @ up.T
    reference = linear(x, weight, bias).float()
    pred, projected = [], []
    for bank, error in zip(banks, (e0,e1), strict=True):
        main = (bank.values @ residual.T).bfloat16()
        pred.append(((main+bias).float()+lowrank).bfloat16().float())
        projected.append(error @ residual.T)
    errors = [q.double()-reference.double() for q in pred]
    move = pred[1].double()-pred[0].double()

    counts = dict(activation_elements=x.numel(), groups=old.block_scale.numel(), output_elements=reference.numel(),
                  code_changes=int((old.codes!=new.codes).sum()), zero_scale_groups=int((old.block_scale.float()==0).sum()))
    per_prompt = {}
    for tag, value in zip(FIELDS, (e0, e1, *projected, *errors, move, None, reference), strict=True):
        terms = errors[0].double()*move.double() if value is None else value.double().square()
        per_prompt[tag] = terms.reshape(8, -1).sum(dim=1).numpy()
    require(np.allclose(per_prompt['output_recoded']-per_prompt['output_stock'],
                        per_prompt['moved_squared']+2*per_prompt['stock_error_dot_move'], rtol=2e-10, atol=1e-10),
            'Output error decomposition failed')
    return counts, per_prompt


def measure(split, audit, scope, spec):
    expected = read(INPUTS/'results.json')['layers']
    rows = {}
    with safe_open(TEACHER,framework='pt') as teacher:
        for name in spec['layers']:
            path = CAL/'svd_iter_r32'/(name+'.pt')
            proof = audit['layers'][name]
            require(digest(path)==proof['state_sha256'], 'Different native state')
            state = archive.load(path)
            require(state['config']['activation_outer']=='unit' and state['permutation'] is None
                    and state['residual_storage']['format']=='nvfp4_e2m1_packed_v1', 'Unexpected physical layout')
            captured, receipt = archive.captured(name,proof['widths'][0],scope,split)
            # Cross-check the actual full set of input words against the previous independent rank audit.
            expected_sha = expected[name][split+'_selected_sha256']
            require(receipt['selected_words_sha256'] == expected_sha, 'Different activation words')
            chosen = torch.from_numpy(captured.reshape(8,20,4,-1)[:,STEPS].copy()).bfloat16().reshape(128,-1)
            w, b = [teacher.get_tensor(name+'.'+k).bfloat16() for k in ('weight','bias')]
            counts, data = compare(chosen,state,w,b)
            rows[name] = dict(counts=counts, input_sha256=archive.words(chosen),
                              prompt_sums={k:v.tolist() for k,v in data.items()})
    freeze(OUT/(split+'.json'), dict(design=digest(OUT/'design.json'), layers=rows))


def summarize(rows, names, selected):
    counts = defaultdict(int)
    sums = {k:np.zeros(8) for k in FIELDS}
    for name in names:
        data = rows[name]
        for k,v in data['counts'].items():
            counts[k] += 0 if (name not in selected and k=='code_changes') else v
        for k in FIELDS:
            if name not in selected and k in ('stock_error_dot_move','moved_squared'):
                continue
            field = k if name in selected else k.replace('_recoded','_stock')
            sums[k] += data['prompt_sums'][field]
    diff = sums['output_recoded']-sums['output_stock']
    outcomes = dict(counts=dict(counts), total_sse={k:float(v.sum()) for k,v in sums.items()},
                    output_delta_sse_by_prompt=diff.tolist(), improved_prompts=int((diff<0).sum()),
                    activation_mse_ratio=float(sums['activation_recoded'].sum()/sums['activation_stock'].sum()),
                    projected_activation_mse_ratio=float(sums['activation_projected_recoded'].sum()/sums['activation_projected_stock'].sum()),
                    output_mse_ratio=float(sums['output_recoded'].sum()/sums['output_stock'].sum()),
                    improved_layers=sum(sum(rows[n]['prompt_sums']['output_recoded']) < sum(rows[n]['prompt_sums']['output_stock'])
                                        for n in names if n in selected))
    return outcomes


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    audit, scope, spec = design()
    family = defaultdict(list)
    names = spec['layers']
    for n in names:
        family[n.split('.',2)[2]].append(n)
    require(len(family)==8 and all(len(v)==28 for v in family.values()), 'Different family structure')
    for split in ('train','heldout'):
        if split=='heldout':
            selected = read(OUT/'selection.json')
            require(selected['train_sha256']==digest(OUT/'train.json'), 'Changed pre-holdout family selection')
        if not (OUT/(split+'.json')).exists():
            measure(split,audit,scope,spec)
        result = read(OUT/(split+'.json'))
        require(result['design']==digest(OUT/'design.json') and list(result['layers'])==names, 'Different measured layers')
        by_family = {k:summarize(result['layers'],v,set(v)) for k,v in family.items()}
        if split=='train':
            freeze(OUT/'selection.json',dict(train_sha256=digest(OUT/'train.json'),families=[k for k,v in by_family.items() if v['output_mse_ratio']<1]))
        chosen = read(OUT/'selection.json')['families']
        selected_sites = {n for k in chosen for n in family[k]}
        freeze(OUT/(split+'_summary.json'), dict(source=digest(OUT/(split+'.json')), families=by_family,
               all=summarize(result['layers'],names,set(names)), train_choice=summarize(result['layers'],names,selected_sites)))
        print(split, 'chosen', chosen, 'all-family output MSE ratio', summarize(result['layers'],names,set(names))['output_mse_ratio'], flush=True)


if __name__=='__main__':
    torch.set_num_threads(3)
    with torch.inference_mode():
        main()
