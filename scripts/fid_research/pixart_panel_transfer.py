"""Hold the real reference bank fixed when measuring transfer of a frozen PixArt FID update."""
import argparse

import numpy as np
from safetensors.torch import load_file

from blackwell_quant.evaluation import load_manifest
from paired_fid_sensitivity import paired_sensitivity
from pixart_fid_response import PARENT, SHRUNK, SCALES
from pixart_fullpanel_fit import prepare
from pixart_last_step_fit import draw, read, sha_tensor
from pixart_scale_fit import checked_prefixes
from pixart_terminal_gradient import digest,checked_checkpoint
from reference_bank_fid import FixedRealBank
from search_fid_features import fid_terms
from search_flux_gains import save

SEED=20261207
DRAWS=24


def run(fit):
    rows, train, rank, real=prepare()
    if fit==SCALES:
        lookup={r['id']:i for i,r in enumerate(rows)}
        train=[lookup[r['id']] for r in load_manifest(fit/'fit_manifest.json')]
    lock=read(fit/'fit_selection.json')
    selection=read(fit/'selection.json')
    design=digest(fit/'design.json')
    if selection['design_sha256']!=design or any(selection[k]!=v for k,v in lock.items()):
        raise ValueError('Frozen selection identity changed')
    key='scales' if fit==SCALES else 'up'
    checkpoint=fit/('frozen_'+key+'.safetensors')
    chosen=lock['training'][lock['fit_winner_index']]['weight']
    weights=load_file(str(checkpoint),device='cpu')
    if digest(checkpoint)!=lock['checkpoint_sha256'] or sha_tensor(weights['logical_'+key])!=chosen:
        raise ValueError('Frozen checkpoint changed')
    fit_rows, rank_rows = [rows[i] for i in train],[rows[i] for i in rank]
    # The comparison uses the same sample count and category counts on BOTH generated panels.
    per_cat=min(len(fit_rows),len(rank_rows))//10
    full_fit = load_manifest(PARENT/'fit_manifest.json')
    excluded={r['id'] for r in full_fit+rank_rows}
    refs=draw(rows,'pixart-panel-transfer-reference-v1',40,excluded)
    fixed_real=real[refs]
    entries=checked_prefixes(rows,train+rank,digest(PARENT/'design.json'))
    outputs={}
    for name,indices,panel in [('fit',train,fit_rows),('rerank',rank,rank_rows)]:
        base=np.stack([entries[i][2] for i in indices])
        if chosen==lock['training'][0]['weight']:
            cand=base
        else:
            cand=np.stack([checked_checkpoint(fit/'features'/chosen/entries[i][0].name,
                     dict(run=design,id=rows[i]['id'],weight=chosen,capture_sha256=entries[i][1]))['feature'].numpy()
                     for i in indices])
        fixed_b=FixedRealBank(base,fixed_real)
        fixed_c=FixedRealBank(cand,fixed_real)
        groups=[np.array([j for j,r in enumerate(panel) if r['category']==c])
                for c in sorted({r['category'] for r in panel})]
        rng=np.random.default_rng(SEED)
        draws=[]
        count=1 if all(len(g)==per_cat for g in groups) else DRAWS
        for _ in range(count):
            ix=np.concatenate([rng.choice(g,per_cat,replace=False) for g in groups])
            ref=real[np.asarray(indices)[ix]]
            fixed=fixed_c.terms(ix)['fid']-fixed_b.terms(ix)['fid']
            if not draws:  # Independently check the sample-Gram code for both arms.
                exact=fid_terms(cand[ix],fixed_real)['fid']-fid_terms(base[ix],fixed_real)['fid']
                if abs(fixed-exact)>1.e-7:
                    raise ValueError('Fixed reference FID differs from direct nuclear norm')
            matched=fid_terms(cand[ix],ref)['fid']-fid_terms(base[ix],ref)['fid']
            draws.append(dict(matched_reference_delta=matched,common_reference_delta=fixed))
        outputs[name]=dict(panel=len(indices),draws=draws,averages={k:float(np.mean([x[k] for x in draws]))
                                                                  for k in draws[0]})
        if name=='rerank':
            sensitivity=paired_sensitivity(cand,base,real[indices],groups=8,seed=SEED)
            outputs[name]['full_panel_paired_sensitivity']={k:sensitivity[k] for k in
                ('full','approximate_t95','groups','group_size','delete_group_se','leave_group_out_delta')}
    save(fit/'panel_transfer.json',dict(generated_per_comparison=10*per_cat,fixed_reference_count=len(refs),
         reference_ids=[rows[i]['id'] for i in refs],selection_sha256=digest(fit/'selection.json'),seed=SEED,
         scope='Post-fit descriptive paired differences. Repeated training subsets overlap. The common real bank '
               'is disjoint from all 400 fitting and 160 rerank rows; all comparisons are category-balanced.',
         panels=outputs))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('method',choices=('up','shrink','scale'))
    a=p.parse_args()
    run({'up':PARENT,'shrink':SHRUNK,'scale':SCALES}[a.method])
