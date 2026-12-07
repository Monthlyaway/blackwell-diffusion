"""Select a step on disjoint images for the existing FID400 gradient and test the frozen step on FID800."""
import argparse
from datetime import datetime, timezone
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import ImageEvaluator
from blackwell_quant.runtime import ROOT,load_pipeline,replace_layers
import pixart_fullpanel_confirm as confirm
from pixart_fullpanel_fit import OUT as PARENT, prepare as fullpanel
from pixart_last_step_fit import LAYER,STATE,read,sha_tensor
from pixart_scale_fit import checked_prefixes
from pixart_terminal_gradient import checked_checkpoint,digest,load_tensors,record,save_tensors
from pixart_terminal_up import canonical_up,replay_up
from pixart_up_fit import FRACTIONS,direction_and_stats
from search_fid_features import fid_terms

OUT=ROOT/'results/pixart/validated_fid_step_v1'
VERIFY=ROOT/'results/pixart/validated_fid_step_confirm800_v1'


def register():
    rows,train,rank,real=fullpanel()
    locked=read(PARENT/'selection.json')
    parent=digest(PARENT/'design.json')
    if locked['design_sha256']!=parent or locked['fit_selection_sha256']!=digest(PARENT/'fit_selection.json'):
        raise ValueError('Unrecognized parent fit')
    stats=read(PARENT/'gradient_diagnostics.json')['statistics']
    gradients,moments=[],[]
    for i in train:
        source=PARENT/'gradients'/(rows[i]['filename']+'.pt')
        item=checked_checkpoint(source,dict(run=parent,id=rows[i]['id']))
        gradients.append(item['gradient'])
        moments.append(item['second_moment'])
    direction,_,_=direction_and_stats(gradients,moments,torch.tensor(stats['equivalent_output_rms'],dtype=torch.float64))
    original=load_tensors(STATE/(LAYER+'.pt'))['up'].bfloat16()
    weights=[(original.double()+f*direction).bfloat16() for f in FRACTIONS]
    if [sha_tensor(w) for w in weights]!=[t['weight'] for t in locked['training']]:
        raise ValueError('Recomputed physical steps differ from original fit')
    spec=dict(parent_design_sha256=parent,parent_selection_sha256=digest(PARENT/'selection.json'),
              parent_response_sha256=digest(PARENT/'response_rerank.json'),
              source_sha256=digest(Path(__file__)),fractions=list(FRACTIONS),
              training='Reuse the complete FID400 gradient, preconditioner, and its five unchanged physical checkpoints.',
              known='The zero and fit-selected step have already been measured on these 160 rows; their near-tie motivated '
                    'this validation search. The 160 rows now select a learning rate; they are development data.',
              selection='Lowest ordinary clean FID160 among all five native steps, zero first on ties. Freeze and compare '
                        'to zero on the separate 800 rows if improvement exceeds 1e-6.',
              extra_budget='At most 480 validation suffix replays, no additional fit image or gradient.')
    file=OUT/'design.json'
    if file.exists():
        if read(file)['design']!=spec:
            raise ValueError('Validation search design changed')
    else:
        if (OUT/'features').exists() or (OUT/'selection.json').exists():
            raise ValueError('Register before measuring additional validation steps')
        record(file,dict(registered_utc=datetime.now(timezone.utc).isoformat(),design=spec),immutable=True)
    return rows,rank,real,weights,locked


@torch.no_grad()
def fit(prepared):
    rows,rank,real,weights,locked=prepared
    exclusive()
    ev=ImageEvaluator(device='cuda',batch_size=1)
    pipe=load_pipeline('pixart')
    replace_layers(pipe.transformer,STATE,'native')
    pipe.transformer.eval().requires_grad_(False)
    pipe.vae.eval().requires_grad_(False)
    if not torch.equal(canonical_up(pipe),weights[0]):
        raise ValueError('Installed up changed')
    parent=digest(PARENT/'design.json')
    run=digest(OUT/'design.json')
    entries=checked_prefixes(rows,rank,parent)
    trials=[]
    for j,(w,f) in enumerate(zip(weights,FRACTIONS,strict=True)):
        features=[]
        wid=sha_tensor(w)
        for i in rank:
            source,signature,base=entries[i]
            if j==0:
                features.append(base)
                continue
            shared=j==locked['fit_winner_index']
            cache=(PARENT if shared else OUT)/'features'/wid/source.name
            keys=dict(run=parent if shared else run,id=rows[i]['id'],weight=wid,capture_sha256=signature)
            if not cache.exists() and not shared:
                _,feature=replay_up(pipe,load_tensors(source),w,ev)
                save_tensors(cache,{**keys,'feature':torch.from_numpy(feature).reshape(2048)})
            features.append(checked_checkpoint(cache,keys)['feature'].numpy())
        val=fid_terms(np.stack(features),real[rank])['fid']
        trials.append(dict(fraction=f,weight=wid,fid=val))
        print('VALIDATED FID160',trials[-1],flush=True)
    if (abs(trials[0]['fid']-locked['rerank_baseline_fid'])>1.e-7 or
            abs(trials[locked['fit_winner_index']]['fid']-locked['rerank_fid'])>1.e-7):
        raise ValueError('Observed control or previous validation point changed')
    i=min(range(len(trials)),key=lambda j:trials[j]['fid'])
    path=OUT/'frozen_up.safetensors'
    if not path.exists():
        tmp=path.with_suffix('.tmp')
        save_file({'logical_up':weights[i].clone(),'original_up':weights[0].clone()},str(tmp))
        tmp.replace(path)
    saved=load_file(str(path))
    if not torch.equal(saved['logical_up'],weights[i]) or not torch.equal(saved['original_up'],weights[0]):
        raise ValueError('Frozen validation winner changed')
    record(OUT/'selection.json',dict(design_sha256=run,checkpoint_sha256=digest(path),validation=trials,
        winner_index=i,fraction=FRACTIONS[i],rerank_fid=trials[i]['fid'],rerank_baseline_fid=trials[0]['fid'],
        run_independent=bool(trials[i]['fid']<trials[0]['fid']-1.e-6)),immutable=True)


def winner():
    sel=read(OUT/'selection.json')
    trials=sel['validation']
    i=min(range(len(trials)),key=lambda j:trials[j]['fid'])
    path=OUT/'frozen_up.safetensors'
    saved=load_file(str(path))
    if (sel['design_sha256']!=digest(OUT/'design.json') or sel['checkpoint_sha256']!=digest(path)
            or [x['fraction'] for x in trials]!=list(FRACTIONS) or not np.isfinite([x['fid'] for x in trials]).all()
            or [x['weight'] for x in trials]!=[x['weight'] for x in read(PARENT/'fit_selection.json')['training']]
            or i!=sel['winner_index'] or FRACTIONS[i]!=sel['fraction']
            or sel['rerank_fid']!=trials[i]['fid'] or sel['rerank_baseline_fid']!=trials[0]['fid']
            or sel['run_independent']!=(trials[i]['fid']<trials[0]['fid']-1.e-6)
            or sha_tensor(saved['logical_up'])!=trials[i]['weight'] or sha_tensor(saved['original_up'])!=trials[0]['weight']):
        raise ValueError('Invalid validation selection')
    return sel,saved


def confirmation(prepare_only):
    rows,groups,prior=confirm.prepare()
    spec={**prior,'fit_design_sha256':digest(OUT/'design.json'),'wrapper_sha256':digest(Path(__file__)),
          'gate':'Winner of five measured native FID160 values against zero. Zero or improvement <=1e-6 skips FID800.',
          'data_use':'The 160 development rows select the step, the separate 800 rows evaluate it. Same prompts and '
                     'measurement protocol as the original FID400 trial. Report paired and independently deployed arms.'}
    file=VERIFY/'preregistration.json'
    if file.exists():
        if read(file)['design']!=spec:
            raise ValueError('Verification protocol changed')
    else:
        if (OUT/'selection.json').exists() or (OUT/'features').exists():
            raise ValueError('Register FID800 before scoring additional FID160 candidates')
        record(file,dict(registered_utc=datetime.now(timezone.utc).isoformat(),design=spec),immutable=True)
    record(VERIFY/'manifest.json',rows,immutable=True)
    if not prepare_only:
        with patch.multiple(confirm,OUT=VERIFY,FIT=OUT,winner=winner):
            confirm.execute(rows,groups,spec)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('prepare','fit','confirm'))
    a=p.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.mode=='confirm':
            confirmation(False)
        else:
            data=register()
            confirmation(True)
            if a.mode=='fit':
                fit(data)
