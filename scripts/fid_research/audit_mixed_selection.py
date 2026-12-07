"""Cross-fit the PixArt step-size choice within the 20 previously scored anchor rows."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from atomic_metadata import atomic_write_text
from search_fid_features import digest, fid_terms


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=Path('results/pixart/terminal_gradient_cpu_scorer'))
    parser.add_argument('--splits',type=int,default=32)
    a=parser.parse_args()
    design=json.loads((a.run/'design.json').read_text())
    selected=json.loads((a.run/'selection.json').read_text())
    panel=Path('results/fid_protocol/anchor1000.json')
    bank=Path('results/pixart/fid_bias_v2/anchor')
    files={'base':bank/'bias_+0.0000/features.npz','real': bank/'real.npz'}
    if (digest(panel)!=design['anchor_manifest_sha256'] or digest(files['base'])!=design['generated_bank_sha256']
            or digest(files['real'])!=design['reference_bank_sha256']):
        raise ValueError('Study bank changed')
    rows=json.loads(panel.read_text())
    ids=[r['id'] for r in rows]
    at=np.array([ids.index(x) for x in design['eval_ids']])
    labels=np.array([rows[i]['category'] for i in at])
    categories=sorted(set(labels))
    if len(categories)!=10 or set(Counter(labels).values())!={2}:
        raise ValueError('Expected two selection prompts in each of ten categories')
    matrices={}
    for k,path in files.items():
        with np.load(path,allow_pickle=False) as f:
            if f['ids'].tolist()!=ids:raise ValueError('Reference row mismatch')
            matrices[k]=f['features']
    base=matrices['base']
    real=matrices['real']
    members={}
    for key,value in selected['scores'].items():
        folder=a.run/'evaluation'/('fraction_'+key)
        cache=torch.load(folder/'features.pt',weights_only=True,map_location='cpu')
        if (cache['run']!=selected['run']
                or cache['png_hashes']!=[digest(folder/(rows[i]['filename']+'.png')) for i in at]):
            raise ValueError('Feature receipt changed')
        members[key]=cache['features'].numpy()
        actual=base.copy()
        actual[at]=members[key]
        if abs(fid_terms(actual,real)['fid']-value['mixed_fid1000'])>1e-7:raise ValueError('Mixed FID mismatch')
    original=base[at]
    control=members['0.0']
    numeric=float(np.sqrt(np.mean((control-original)**2)))
    shift={k:float(np.sqrt(np.mean((x-control)**2))) for k,x in members.items()}
    # All members share the same 990 untouched rows within a half. Leave the
    # nonqueried positions at their original historical realization in each half.
    rng=np.random.default_rng(9094)
    assignments=rng.choice(2**9,replace=False,size=a.splits)
    records=[]
    for mask in assignments:
        flips=[0]+[(int(mask)>>index)&1 for index in range(9)]
        left=np.array([np.flatnonzero(labels==c)[j] for c,j in zip(categories,flips,strict=True)])
        right=np.setdiff1d(np.arange(len(at)),left)
        scores=[]
        for indices in (left,right):
            table={}
            for key,member in members.items():
                mixed=base.copy()
                mixed[at[indices]]=member[indices]
                table[key]=fid_terms(mixed,real)['fid']
            scores.append(table)
        for i,j in ((0,1),(1,0)):
            choice=min(scores[i],key=scores[i].get)
            records.append(dict(partition=int(mask), fit_half=i, selected=choice,
                                fit_delta=scores[i][choice]-scores[i]['0.0'],
                                other_delta=scores[j][choice]-scores[j]['0.0'],
                                other_half_winner=min(scores[j],key=scores[j].get)))
    winner=selected['winner_fraction']
    report=dict(design_sha256=digest(a.run/'design.json'), selection_sha256=digest(a.run/'selection.json'),
                rms_same_state_repeat=numeric, rms_vs_native_repeat=shift, selection_images=20,
                unique_unordered_splits=a.splits, chosen_counts=dict(Counter(x['selected'] for x in records)),
                mean_fitting_delta=float(np.mean([x['fit_delta'] for x in records])),
                mean_other_half_delta=float(np.mean([x['other_delta'] for x in records])),
                same_winner_fraction=float(np.mean([x['selected']==x['other_half_winner'] for x in records])),
                full_20_winner=winner, records=records,
                scope='Post-selection diagnostic on the same 20 rows; splits overlap. No new seed draws or independent test data.')
    atomic_write_text(a.run/'within_panel_selection.json',json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='records'}))


if __name__=='__main__':
    main()
