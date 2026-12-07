"""Replay frozen native-repeat scores per fold and separate a changed image bank from changed routing."""
import json
from pathlib import Path

import numpy as np

from flux_dev_prompt_repeat4 import array_hash, common_text, compare, inputs, overlay
from flux_dev_prompt_repeat4_register import OUT
from pixart_poll_winner import store_result
from sana_budget_fid_math import FixedReference
from verify_flux_prompt_gain import digest, read, require


def crossed_scores(base, units, challenger, masks, subset):
    n=len(challenger)
    table={}
    for image_source, unit in units.items():
        image_bank=base.bind(np.vstack([unit,challenger]))
        table[image_source]={}
        for mask_source, mask in masks.items():
            selected=subset+mask[subset]*n
            table[image_source][mask_source]=image_bank.fid(selected)
    return table


def split_effect(table):
    a,b=table['original'],table['repeat']
    image=((b['original']-a['original'])+(b['repeat']-a['repeat']))*.5
    route=((a['repeat']-a['original'])+(b['repeat']-b['original']))*.5
    return dict(image_bank=image,rerouted=route,total=b['repeat']-a['original'])


def run():
    report=read(OUT/'result.json')
    original,ids,bank,real=inputs()
    require(report['protocol']==digest(OUT/'protocol.json') and report['features']==digest(OUT/'cpu_four_features.npz'),
            'Original experiment or feature bytes changed')
    _,held=common_text(ids)
    require(compare(report['fits'],held)==report['comparison'],'Policy comparison differs')
    with np.load(OUT/'cpu_four_features.npz',allow_pickle=False) as f:
        require(f['ids'].tolist()==ids[:4],'Different perturbed IDs')
        units={k:overlay(bank['unit'],f[k]) for k in ('original','repeat')}
    for k,u in units.items():
        require(array_hash(u[:4])==report['bank_identity'][k]['four_unit'] and
                array_hash(u[4:])==report['bank_identity'][k]['unit_remainder'],'Image bank differs')
    masks={k:np.asarray(v['oof_predicted_cost'])<0 for k,v in report['fits'].items()}
    labels=np.asarray(original['folds'])
    base=FixedReference(real)
    panel=crossed_scores(base,units,bank['challenger'],masks,np.arange(len(ids)))
    for key in masks:
        require(abs(panel[key][key]-report['fits'][key]['oof_scores']['adaptive'])<1e-8,'Full panel FID differs')
    per_fold=[]
    for i in range(4):
        rows=np.flatnonzero(labels==i)
        scored=crossed_scores(base,units,bank['challenger'],masks,rows)
        per_fold.append(dict(fold=i,n=len(rows),repeat_ids_in_fold=[ids[j] for j in rows if j<4],
                             original_high=int(masks['original'][rows].sum()),repeat_high=int(masks['repeat'][rows].sum()),
                             FID32_by_image_bank_then_mask=scored))
    result=dict(source=digest(OUT/'result.json'),implementation=digest(Path(__file__)),
                post_hoc='Descriptive two-factor decomposition after both fits were frozen. No candidate selection.',
                FID128_by_image_bank_then_mask=panel,average_two_orders=split_effect(panel),per_fold=per_fold)
    store_result(OUT/'effects.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    run()
