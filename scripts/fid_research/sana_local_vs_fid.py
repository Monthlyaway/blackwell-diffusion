"""Choose a reconstruction-only control on the same five native SANA rank32 probes as FID128."""
import argparse
import fcntl
from pathlib import Path

import torch
from safetensors import safe_open

import sana_masked_kv_fid as search
import sana_masked_kv_proposal as fit
from search_fid_features import digest
from search_gains import record

OUT = fit.OUT.parent / 'local_vs_image_fid_v1'
POINTS = search.PROBES


def register():
    path = OUT/'design.json'
    plan = dict(parent_implementation_sha256=digest(fit.OUT/'fid_implementation.json'),
                weights_sha256=digest(fit.OUT/'proposals.safetensors'), calibration_sha256=digest(fit.OUT/'calibration_receipt.json'),
                parent_design_sha256=digest(fit.OUT/'design.json'), candidates=[list(v) for v in POINTS],
                selection='Minimize average over 40 layers of the training projection MSE divided by its own baseline. '
                          'Within each layer average over 250 prompts, then equally over the negative / positive branches, '
                          'with uniform weight on active tokens. Deployable BF16 up interpolation and decoded residual rounding. '
                          'First minimum in the same five-probe order as the FID optimizer.',
                comparison='Report the actual FID128 of this local choice beside the realized FID128 winner restricted to the '
                           'same five physical configurations and the full FID128 optimizer. Compare all three frozen choices '
                           'with ordinary SVD32 on the same 400 independent prompts. Reuse matched physical arms. '
                           'No candidate chosen by this control revision advances based on that split.',
                scope='Compare objectives with the same underlying K/V directions. Local scoring uses no generated images. '
                      'The two five-probe choices have the same candidate set and different compute costs.',
                implementation=digest(Path(__file__)))
    if not path.is_file():
        if (fit.OUT/'probes128/features').exists() or (fit.OUT/'proposal.json').exists():
            raise ValueError('Register the comparator before observing the image FID probes')
    record(path,plan,immutable=True)
    return plan


@torch.inference_mode()
def choose_local(plan):
    rows, state_dir, source = fit.static_inputs()
    bank = fit.load_proposals()
    old = fit.read(fit.OUT/'calibration_receipt.json')
    with safe_open(fit.decoder.MODEL, framework='pt', device='cpu') as teacher:
        # Same caption/weight convention as the parent. Slice off diagnostics before fitting any choice.
        full, pop, _ = fit.captions(teacher,rows,source)
        weights, _ = pop['fit']
        x = full[:len(weights)]
        moments = {}
        for name in fit.NAMES:
            state = fit.decoder.load(state_dir/(name+'.pt'))
            weight,bias = [teacher.get_tensor(name+'.'+k).bfloat16() for k in ('weight','bias')]
            residual, low, target, _ = fit.decoder.project(x,state,weight,bias)
            original, proposed = bank[name]
            down = (state['down'].bfloat16().double()/state['smooth'].bfloat16().double()).bfloat16()
            hidden = fit.decoder.rounded(x.float() @ down.float().T)
            moments[name] = {}
            for gain in (0.,.5,1.):
                if gain == 0:
                    value = low
                else:
                    up = proposed if gain==1 else (original.double()+gain*(proposed.double()-original.double())).bfloat16()
                    value = hidden @ up.float().T
                output = fit.decoder.predict(residual,value,bias,1.)
                loss = float(weights @ (target-output).double().square().mean(1))
                moments[name][str(gain)] = loss
            for g,role in [(0.,'original'),(1.,'proposal')]:
                # CPU GEMM on the fit-only/token batch may differ slightly from the larger captured batch.
                reference = old['layers'][name]['local_mse']['fit'][role]['mean']
                if abs(moments[name][str(g)]/reference-1)>1e-3:
                    raise ValueError('Training projection reconstruction differs at '+name)
    scores = {search.label(p):sum(loss[str(p[int(name.endswith('to_v'))])]/loss['0.0'] for name,loss in moments.items())/len(moments)
              for p in POINTS}
    chosen = min(POINTS,key=lambda p:scores[search.label(p)])
    result = dict(design_sha256=digest(OUT/'design.json'), parent_implementation_sha256=plan['parent_implementation_sha256'],
                  local_scores=scores, layers=moments, winner=search.label(chosen), gains=list(chosen), n=250, generated_images=0)
    record(OUT/'local_selection.json',result,immutable=True)
    print(result['winner'],scores,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','fit'))
    args = parser.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = register()
        if args.stage=='fit':
            choose_local(protocol)
