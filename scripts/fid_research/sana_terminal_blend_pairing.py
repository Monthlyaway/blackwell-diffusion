"""Measure paired held-out image-feature fidelity and repeat discrepancy for the fixed terminal blends."""
import argparse
from datetime import datetime, timezone
import fcntl
from pathlib import Path

import numpy as np
import torch

from pixart_poll_winner import store_result
from sana_terminal_blend_register import OUT, ROOT, SOURCE, read, require, sha, write
import sana_terminal_image_response as source


def bind():
    chosen = read(OUT/'fit.json')
    design = dict(fit_sha256=sha(OUT/'fit.json'),driver_sha256=sha(Path(__file__)),coefs={k:chosen['coefficients'][k]
                  for k in ('stock','image_fd','local_mse')},source_heldout_features=sha(SOURCE/'features.npz'),
                  heldout_ids=read(OUT/'design.json')['design']['heldout'],
                  objective='Secondary paired endpoint fidelity and realization-stability readout added after the fit grid result, before the completed held-out aggregate. Re-extract each held-out PNG on CPU. Across 8 prompts, report equal-weight mean squared Euclidean distance in 2048D to the decoded same-state BF16 terminal teacher and half squared distance between the two Native draws. No new selection, statistical significance or attribution.')
    path = OUT/'feature_pairing_design.json'
    if path.exists():
        require(read(path)['design'] == design, 'Different held-out paired diagnostics')
    else:
        require(not (OUT/'result.json').exists(), 'Register the extra endpoint readout before the completed held-out result')
        write(path,dict(utc=datetime.now(timezone.utc).isoformat(),design=design))
    return design


def score(design):
    from hashlib import sha256
    test = read(OUT/'result.json')
    require(test['fit'] == design['fit_sha256'] and test['heldout_ids'] == design['heldout_ids'], 'Different cross-prompt experiment')
    old = read(SOURCE/'render.json')
    with np.load(SOURCE/'features.npz',allow_pickle=False) as src:
        indices = [src['ids'].tolist().index(k) for k in design['heldout_ids']]
        teacher = src['teacher'][indices]
    manifest = {r['id']:r for r in read(ROOT/'artifacts/data/calibration.json')}
    scorer = source.ImageEvaluator(device='cpu',batch_size=1)
    def extract(path,expected):
        require(sha(path) == expected, 'Unmatched image for paired Inception readout')
        return scorer.fid_features([path])[0]
    for j,k in enumerate(design['heldout_ids']):
        key = manifest[k]['filename']
        rec = SOURCE/'rows'/(key+'.json')
        require(sha(rec) == old['row_sha256'][indices[j]], 'Wrong teacher row receipt')
        vec = extract(source.CACHE/key/'teacher.png',read(rec)['png_sha256']['teacher'])
        require(np.array_equal(vec,teacher[j]), 'Different terminal teacher features')
    teacher = teacher.astype(np.float64)
    data,summary = {},{}
    for k,a in design['coefs'].items():
        draws = {}
        for run in ('native','native_repeat'):
            receipts = test['image'][run]['rows'][k]
            require([r['id'] for r in receipts] == design['heldout_ids'] and all(r['generation']==run and r['coefficient']==a for r in receipts),
                    'Different generation or selected coefficient')
            x = [extract(ROOT/r['image'],r['png_sha256']) for r in receipts]
            require(all(sha256(v.tobytes()).hexdigest()==r['feature_sha256'] for v,r in zip(x,receipts,strict=True)),
                    'Changed per-PNG feature vector')
            draws[run] = np.stack(x).astype(np.float64)
        distances = {run+'_teacher_sq_l2':np.square(v-teacher).sum(1) for run,v in draws.items()}
        distances['draw_half_sq_l2'] = np.square(draws['native']-draws['native_repeat']).sum(1)*.5
        data[k] = {name:v.tolist() for name,v in distances.items()}
        summary[k] = {name:float(v.mean()) for name,v in distances.items()}
    store_result(OUT/'feature_pairing.json',dict(design=sha(OUT/'feature_pairing_design.json'),source=sha(OUT/'result.json'),
                 coefficient=design['coefs'],heldout_ids=design['heldout_ids'],per_prompt=data,mean=summary))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('bind','score'))
    stage = cli.parse_args().stage
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    with (OUT/'.pair.lock').open('a') as lock, torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX)
        design = bind()
        if stage == 'score':
            score(design)
