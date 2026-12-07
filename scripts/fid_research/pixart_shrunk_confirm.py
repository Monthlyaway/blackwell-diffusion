"""Run the predeclared FID800/latency comparison for the shrinkage FID400 winner."""
import argparse
from datetime import datetime, timezone
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
from safetensors.torch import load_file
import torch

import pixart_fullpanel_confirm as confirmation
from pixart_last_step_fit import read, sha_tensor
from pixart_shrunk_fid import OUT as FIT
from pixart_terminal_gradient import digest, record
from blackwell_quant.runtime import ROOT

OUT = ROOT/'results/pixart/shrunk_up_confirm800_v1'


def winner():
    selection = read(FIT/'selection.json')
    training = read(FIT/'fit_selection.json')
    ckpt = FIT/'frozen_up.safetensors'
    candidates = read(FIT/'direction.json')['physical_candidate_sha256']
    fractions = read(FIT/'design.json')['design']['fractions']
    trials = training['training']
    if (not all(selection[k]==v for k,v in training.items())
            or selection['design_sha256']!=digest(FIT/'design.json') or selection['checkpoint_sha256']!=digest(ckpt)
            or [r['weight'] for r in trials]!=candidates or [r['fraction'] for r in trials]!=fractions
            or not np.isfinite([r['fid'] for r in trials]+[selection['rerank_fid'],selection['rerank_baseline_fid']]).all()):
        raise ValueError('Shrinkage fit record changed')
    i = min(range(len(trials)),key=lambda j: trials[j]['fid'])
    args = load_file(str(ckpt))
    better = selection['rerank_fid']<selection['rerank_baseline_fid']-1.e-6
    if (selection['fit_winner_index']!=i or selection['fraction']!=fractions[i]
            or set(args)!={'logical_up','original_up'}
            or any(t.dtype!=torch.bfloat16 or t.shape!=(1152,32) for t in args.values())
            or sha_tensor(args['logical_up'])!=candidates[i] or sha_tensor(args['original_up'])!=candidates[0]
            or better!=selection['run_independent'] or (better and candidates[i]==candidates[0])):
        raise ValueError('Invalid frozen shrinkage weights or promotion')
    return selection,args


def run(prepare_only):
    rows,labels,base = confirmation.prepare()
    parent = confirmation.OUT/'preregistration.json'
    spec = {**base,'fit_design_sha256':digest(FIT/'design.json'),
            'source_preregistration_sha256':digest(parent),'wrapper_sha256':digest(Path(__file__)),
            'data_use':'Same 800 independent prompts and timing procedure as unshrunk FID400. '
            'Same source data and panel across methods. No candidate-specific search on these 800 rows.'}
    file = OUT/'preregistration.json'
    if file.exists():
        if read(file)['design'] != spec:
            raise ValueError('Shrinkage confirmation protocol changed')
    else:
        if (FIT/'fit_selection.json').exists():
            raise ValueError('Register before observing the shrinkage fit winner')
        record(file,dict(registered_utc=datetime.now(timezone.utc).isoformat(),design=spec),immutable=True)
    record(OUT/'manifest.json',rows,immutable=True)
    if not prepare_only:
        with patch.multiple(confirmation,OUT=OUT,FIT=FIT,winner=winner):
            confirmation.execute(rows,labels,spec)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.prepare)
