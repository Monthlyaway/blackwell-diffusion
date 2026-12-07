"""Check the archived GPTQ on/off intervention in two calibration backgrounds."""
from collections import Counter
from pathlib import Path
import os

import torch

from pixart_archive_factor_weights import ARCHIVE, OUT
from pixart_archive_physical_identity import checkpoint, signature
from pixart_archive_screen_features import digest, read, require
from search_gains import record

ARMS = ('naive_unsmoothed','naive_gptq','svd_iter_r32','svd_iter_r32+gptq')
SWITCH = OUT / 'gptq_weights.json'


def scan():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU-only GPTQ scan')
    torch.set_num_threads(1)
    src = ARCHIVE/'extraction.json'
    archive = read(src)['arms']
    inputs = {a:checkpoint(archive[a]) for a in ARMS}
    names = sorted(inputs[ARMS[0]][1])
    require(len(names)==280 and all(set(index)==set(names) for _,index in inputs.values()),'Unmatched projections')
    counts = {key:Counter() for key in ('rank0','rank32')}
    proofs = {}
    for name in names:
        projected = []
        states = []
        for a in ARMS:
            directory,index = inputs[a]
            p = directory/name
            projected.append(signature(p,index[name]))
            states.append(torch.load(p,map_location='cpu',mmap=True,weights_only=True))
        require(all(s['source_signature']==states[0]['source_signature']
                    and s['split']==states[0]['split'] and s['source']==states[0]['source']
                    and torch.equal(s['calibration_indices'],states[0]['calibration_indices'])
                    and torch.equal(s['heldout_indices'],states[0]['heldout_indices']) for s in states),'Different input capture or row')
        configs = [s['requested_config'] for s in states]
        expected = {k:v for k,v in configs[0].items() if k not in ('method','gptq','smoothing','rank')}
        require(all({k:v for k,v in c.items() if k not in ('method','gptq','smoothing','rank')}==expected for c in configs)
                and [c['gptq'] for c in configs]==[False,True,False,True] and
                [c['smoothing'] for c in configs]==[False,False,True,True] and [c['rank'] for c in configs]==[0,0,32,32],
                'Unmatched factorial settings at '+name)
        proofs[name] = {}
        for key,idx in (('rank0',0),('rank32',2)):
            a,b = projected[idx:idx+2]
            changed = [k for k in a['tensors'] if a['tensors'][k]!=b['tensors'][k]]
            require(a['tensors'].keys()==b['tensors'].keys() and a['activation']==b['activation']
                    and not set(changed)-{'qweight'},'GPTQ changes another physical parameter at '+name)
            u,v = [s['residual_nibbles'] for s in states[idx:idx+2]]
            # Signed zero has identical E2M1 value. These counts describe stored codes.
            change = 0
            for shift in (0,4):
                left,right = (u>>shift)&15,(v>>shift)&15
                change += int(((left!=right)&(((left|right)&7)!=0)).sum())
            c = counts[key]
            left,right = [s['metrics']['heldout'] for s in states[idx:idx+2]]
            require((left['tokens'],left['outputs'])==(right['tokens'],right['outputs']), 'Different local panel size')
            weight = left['tokens']*left['outputs']
            c['heldout_outputs'] += weight
            c['no_gptq_squared_error_sum'] += left['mse']*weight
            c['gptq_squared_error_sum'] += right['mse']*weight
            c['gptq_local_mse_improves'] += int(right['mse']<left['mse'])
            c['layers'] += 1
            c['changed_packed_qweight'] += int('qweight' in changed)
            c['changed_checkpoint_codes'] += change
            c['total_codes'] += 2*u.numel()
            proofs[name][key] = dict(no_gptq=a['signature'],with_gptq=b['signature'],
                                     changed_packed=changed,stored_changed_codes=change,stored_codes=2*u.numel(),
                                     local_no_gptq=left,local_gptq=right)
    record(SWITCH,dict(driver_sha256=digest(Path(__file__)),archive_sha256=digest(src),factor_order=list(ARMS),
                       factor_1='Unsmoothed zero logical rank versus full39 smoothing plus iterated SVD rank32',
                       factor_2='Enable GPTQ residual rounding at the selected preparation',
                       changed={k:dict(v) for k,v in counts.items()},projections=proofs),immutable=True)
    print({k:dict(v) for k,v in counts.items()},flush=True)


if __name__=='__main__':
    scan()
