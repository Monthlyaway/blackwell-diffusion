"""Repeat the native E4M3 scale fit at the same 400-image training budget as the rank32 fit."""
import argparse
from datetime import datetime,timezone
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch

from pixart_fullpanel_fit import OUT as PREFIX,prepare as fullpanel
from pixart_last_step_fit import LAYER,STATE,read,sha_tensor
import pixart_scale_fit as prior
from pixart_terminal_gradient import digest,load_tensors,record
from blackwell_quant.runtime import ROOT

OUT=ROOT/'results/pixart/fullpanel_scale_fid400_v1'


def prepare():
    rows,train,rank,real=fullpanel()
    old=read(prior.OUT/'selection.json')
    if (old['design_sha256']!=digest(prior.OUT/'design.json') or len(train)!=400 or len(rank)!=160
            or set(train)&set(rank) or not (prior.OUT/'scale_stability.json').exists()):
        raise ValueError('Incomplete earlier scale result or wrong matched budget')
    original=load_tensors(STATE/(LAYER+'.pt'))['scales']
    if original.shape!=(1152,288) or original.dtype!=torch.float8_e4m3fn:
        raise ValueError('Wrong original NVFP4 scales')
    spec=dict(parent_sha256=digest(PREFIX/'design.json'),original_scale_sha256=sha_tensor(original),
        earlier_scale_selection_sha256=digest(prior.OUT/'selection.json'),earlier_scale_diagnostics_sha256=digest(prior.OUT/'scale_stability.json'),
        fit_manifest_sha256=digest(PREFIX/'fit_manifest.json'),rerank_manifest_sha256=digest(PREFIX/'rerank_manifest.json'),
        fit_real_sha256=sha_tensor(torch.from_numpy(real[train])),rerank_real_sha256=sha_tensor(torch.from_numpy(real[rank])),
        budgets=list(prior.BUDGETS),settings=dict(model='PixArt-Sigma',steps=20,resolution=1024,call=20,layer=LAYER),
        objective='Exact standalone FID400 on all 400 prompts. Sum native physical-scale straight-through gradients, '
                  'score zero and the same three one-ULP budgets as FID100 by actual native terminal replay.',
        frozen_decision='Fit minimum locks a single physical checkpoint. Compare against SVD32 on the shared 160 '
                        'development rows, including a paired delete-group interval. Report even if no improvement.',
        primary_comparison='FID100 versus FID400 fitting of exactly the same E4M3 scale parameterization and optimizer; '
                           'FID400 versus rank32 FID400 at the same data and VJP budget. Number and mechanics of physical proposals differ.',
        data_use='The FID100 and rank32 rerank outcomes are known. No FID800 scores used. This is a separate '
                 'matched-budget ablation; it does not enter the already locked four-way final5000 selection.',
        budget=dict(new_trajectories=0,new_vjps=400,nonzero_fit_replays_at_most=1200,rerank_replays_at_most=160),
        implementation={p.name:digest(p) for p in (Path(__file__),Path(prior.__file__),Path(__file__).with_name('pixart_terminal_scale.py'))})
    file=OUT/'design.json'
    if file.exists():
        if read(file)['design']!=spec:
            raise ValueError('Matched-budget protocol changed')
    else:
        if (OUT/'gradients').exists() or (OUT/'fit_selection.json').exists():
            raise ValueError('Register before measuring the 400-row scale candidate')
        record(file,dict(registered_utc=datetime.now(timezone.utc).isoformat(),design=spec),immutable=True)
    record(OUT/'fit_manifest.json',[rows[i] for i in train],immutable=True)
    return rows,train,rank,real


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        data=prepare()
        if not args.prepare:
            with patch.object(prior,'OUT',OUT):
                prior.fit(data)
