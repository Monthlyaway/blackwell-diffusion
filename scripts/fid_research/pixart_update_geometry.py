"""Measure how FID gradient shrinkage changes the physical rank32 update at matched output RMS."""
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch

from blackwell_quant.evaluation import load_manifest
from pixart_fullpanel_fit import OUT as PLAIN
from pixart_last_step_fit import read,sha_tensor
from pixart_shrunk_fid import OUT as SHRUNK
from pixart_terminal_gradient import checked_checkpoint,digest
from pixart_validated_step import OUT as STEP
from search_flux_gains import save


def main():
    designs={name:read(out/'selection.json') for name,out in [('plain',PLAIN),('shrink',SHRUNK)]}
    matrices={}
    for name,out in [('plain',PLAIN),('shrink',SHRUNK)]:
        path=out/'frozen_up.safetensors'
        state=load_file(str(path),device='cpu')
        decision=designs[name]
        if digest(path)!=decision['checkpoint_sha256'] or sha_tensor(state['logical_up'])!=decision['training'][decision['fit_winner_index']]['weight']:
            raise ValueError('Unexpected frozen physical state')
        matrices[name]=state['logical_up'].double()-state['original_up'].double()
        if name=='plain':
            orig=state['original_up']
        elif not torch.equal(orig,state['original_up']):
            raise ValueError('Compared updates start at different weights')
    if designs['plain']['fraction']!=designs['shrink']['fraction']:
        raise ValueError('Physical output-step budgets differ')
    parent=digest(PLAIN/'design.json')
    rows=load_manifest(PLAIN/'fit_manifest.json')
    moments=torch.stack([checked_checkpoint(PLAIN/'gradients'/(r['filename']+'.pt'),
                        dict(run=parent,id=r['id']))['second_moment'] for r in rows]).double()
    mean=moments.mean(0)
    e,v=torch.linalg.eigh(mean)
    keep=np.asarray(read(SHRUNK/'direction.json')['statistics']['shrinkage'])>0
    factors={}
    results={}
    for name,delta in matrices.items():
        z=delta@v
        energy=z.square().sum(0)*e
        expected=((delta@mean)*delta).sum()
        if not torch.allclose(energy.sum(),expected):
            raise ArithmeticError('Activation basis failed energy conservation')
        factors[name]=z*e.clamp_min(0).sqrt()
        per_prompt=torch.einsum('oq,nqr,or->n',delta,moments,delta)/len(delta)
        results[name]=dict(weight_rms=float(delta.square().mean().sqrt()),relative_frobenius=float(delta.norm()/orig.double().norm()),
            output_rms=float((expected/len(delta)).sqrt()),output_rms_prompt_p10_p50_p90=np.quantile(per_prompt.sqrt(),[.1,.5,.9]).tolist(),
            top_activation_direction_output_energy_fraction=float(energy[-1]/energy.sum()),
            output_energy_fraction_in_14_retained_directions=float(energy[keep].sum()/energy.sum()),
            activation_mode_output_energy=(energy/energy.sum()).tolist())
    # Match by training gain, without using validation FID to choose a plain comparator.
    sh=designs['shrink']['training'][designs['shrink']['fit_winner_index']]
    peer=min(designs['plain']['training'],key=lambda a:abs(a['fid']-sh['fid']))
    val=read(STEP/'selection.json')
    matched=next(x for x in val['validation'] if x['weight']==peer['weight'])
    out=dict(arms=results,parameter_cosine=float(torch.cosine_similarity(matrices['plain'].flatten(),matrices['shrink'].flatten(),dim=0)),
        activation_weighted_cosine=float(torch.cosine_similarity(factors['plain'].flatten(),factors['shrink'].flatten(),dim=0)),
        matched_by_training_fid=dict(shrink_fraction=sh['fraction'],plain_fraction=peer['fraction'],shrink_fit_fid=sh['fid'],
            plain_fit_fid=peer['fid'],plain_validation_fid=matched['fid'],shrink_validation_fid=designs['shrink']['rerank_fid']),
        source_sha256={k:digest(v/'selection.json') for k,v in [('plain',PLAIN),('shrink',SHRUNK),('validated_step',STEP)]},
        implementation_sha256=digest(Path(__file__)),scope='Pre-output-rounding RMS in the measured native hidden activation second moments. '
        'Compares frozen checkpoints and previously generated images. Matched-training-loss comparison is post-hoc.')
    save(SHRUNK/'update_geometry.json',out)


if __name__=='__main__':
    main()
