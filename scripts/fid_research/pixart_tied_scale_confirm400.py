"""Confirm the FID160-gated row-tied scale winner by ordinary PixArt native generation on 400 fresh rows."""
import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
from safetensors.torch import load_file
import torch

from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import ImageEvaluator
from blackwell_quant.runtime import ROOT, embedding_provenance, encode_manifest, encoder_cache_key, load_pipeline, replace_layers
from pixart_bias_search import score_precision
import pixart_fid_kid_confirm400 as headtohead
from pixart_fid_kid_panel400 import orders
from pixart_last_step_fit import CONFIG, STATE, read, sha_tensor
from pixart_last_step_paired2000 import T5, objhash, paired_estimates
import pixart_scale_confirm as physical
from pixart_terminal_gradient import digest, record
from pixart_terminal_scale import FP8, canonical_scales, pack_scales, unpack_scales
from pixart_tied_scale_panel400 import FITS, OUT, PARENT, register
from promote_pixart import complete_references
from run_experiments import state_fingerprint
from search_fid_features import cache_features, fid_terms
from single_image_io import atomic_save_png

PAIRS = [('tied','svd32'),('raw','svd32'),('tied','raw')]


def bind(spec):
    native = read(CONFIG)
    parent = read(PARENT/'design.json')['design']
    model = ROOT/'artifacts/models/pixart'
    code = Path(__file__).parent
    if (native['execution_kind']!='native' or native['backend']!='native' or native['state_fingerprint']!=state_fingerprint(STATE)
            or (native['denoising_steps'],native['resolution'],native['batch_size'])!=(20,1024,1)
            or native['encoder_provenance']!=embedding_provenance('pixart') or digest(CONFIG)!=spec['native_config_sha256']
            or any(digest(ROOT/'src/blackwell_quant'/k)!=v for k,v in native['runtime_sha256'].items())
            or any(digest(model/k)!=v for k,v in parent['deployed_model_files'].items())):
        raise ValueError('Original native generator, encoder or model weights changed')
    paths=[Path(__file__),*(code/f for f in ('pixart_tied_scale_panel400.py','pixart_fid_kid_confirm400.py','pixart_fid_kid_panel400.py',
        'pixart_scale_confirm.py','pixart_up_confirm.py','pixart_terminal_scale.py','pixart_terminal_packed.py','pixart_last_step_paired2000.py',
        'promote_pixart.py','pixart_bias_search.py')),ROOT/'scripts/search_fid_features.py',ROOT/'scripts/single_image_io.py',
        ROOT/'src/blackwell_quant/evaluation.py']
    identity=dict(protocol_sha256=digest(OUT/'protocol.json'),native_state_fingerprint=native['state_fingerprint'],
                  model_files=parent['deployed_model_files'],encoder_sha256=native['encoder_provenance']['sha256'],
                  dependencies={str(p.relative_to(ROOT)):digest(p) for p in paths})
    record(OUT/'implementation.json',identity,immutable=True)


def load_winner(role, spec):
    folder=FITS[role]
    lock=read(folder/'fit_selection.json')
    ckpt=folder/'frozen_scales.safetensors'
    grid=lock['training']
    values=[r['fid'] for r in grid]
    if (lock['design_sha256']!=spec['fit_protocol_sha256'][role] or lock['fit_count']!=400
            or lock['frozen_sha256' if role=='tied' else 'checkpoint_sha256']!=digest(ckpt)
            or not np.isfinite(values).all() or [r['fraction'] for r in grid]!=spec['budgets']
            or int(np.argmin(values))!=lock['fit_winner_index'] or lock['fraction']!=grid[lock['fit_winner_index']]['fraction']):
        raise ValueError(f'Unaudited {role} FID400 training minimum')
    choice=grid[lock['fit_winner_index']]
    w=load_file(str(ckpt),device='cpu')
    if set(w)!={'logical_scales','original_scales'} or any(v.shape!=(1152,288) or v.dtype!=FP8 for v in w.values()):
        raise ValueError('Invalid physical scale tensors')
    original,chosen=w['original_scales'],w['logical_scales']
    a,b=[x.view(torch.uint8) for x in (original,chosen)]
    delta=b.short()-a.short()
    if (not sha_tensor(original)==spec['original_scale_sha256']==grid[0]['weight'] or sha_tensor(chosen)!=choice['weight']
            or (a>126).any() or (b>126).any() or delta.abs().max()>1 or ((a==0)&(delta!=0)).any()
            or delta.count_nonzero().item()!=choice['changed_bytes' if role=='tied' else 'changed_groups']):
        raise ValueError(f'Frozen {role} scale bytes differ from recorded physical proposal')
    packed=pack_scales(chosen)
    if (not torch.equal(unpack_scales(packed).view(torch.uint8),b)
            or role=='tied' and (choice['packed_sha256']!=sha_tensor(packed) or ((delta.min(1).values<0)&(delta.max(1).values>0)).any())):
        raise ValueError(f'Invalid packed or row-tied physical scale proposal {role}')
    return lock,original,chosen


def gate(scores):
    if set(scores)!={'svd32','raw','tied'} or not np.isfinite(list(scores.values())).all():
        raise ValueError('Expected three finite development FIDs')
    return bool(scores['tied'] < min(scores['svd32'],scores['raw']) - 1e-6)


def distinct(weights):
    roles,unique,seen={},{},{}
    for k in ('svd32','raw','tied'):
        h=sha_tensor(weights[k])
        arm=seen.setdefault(h,k)
        unique.setdefault(arm,weights[k])
        if not torch.equal(unique[arm].view(torch.uint8),weights[k].view(torch.uint8)):
            raise ValueError('Physical scale alias mismatch')
        roles[k]=arm
    return roles,unique


def freeze(spec):
    locks,weights={},{}
    for k in ('raw','tied'):
        locks[k],base,weights[k]=load_winner(k,spec)
        if k=='raw':
            weights['svd32']=base
        elif sha_tensor(weights['svd32'])!=sha_tensor(base):
            raise ValueError('Raw and tied origins differ')
    tied,raw=FITS['tied'],FITS['raw']
    cmp,raw_sel=read(tied/'comparison160.json'),read(raw/'selection.json')
    impl=read(tied/'implementation.json')
    design=read(tied/'design.json')['design']
    if (impl['protocol_sha256']!=digest(tied/'design.json') or any(digest(ROOT/k)!=v for k,v in impl['sources'].items())
            or cmp['implementation_sha256']!=digest(tied/'implementation.json') or locks['tied']['implementation_sha256']!=cmp['implementation_sha256']
            or (cmp['status'],cmp['n'])!=('measured',160) or cmp['selection_sha256']!=digest(tied/'fit_selection.json')
            or cmp['raw_selection_sha256']!=digest(raw/'selection.json') or cmp['manifest_sha256']!=design['development_sha256']
            or cmp['reference_features_sha256']!=design['development_real_sha256'] or cmp['group_sha256']!=design['group_sha256']
            or cmp['weights']!={k:sha_tensor(v) for k,v in weights.items()}
            or raw_sel['rerank_count']!=160 or raw_sel['fit_selection_sha256']!=digest(raw/'fit_selection.json')
            or any(raw_sel[k]!=v for k,v in locks['raw'].items())
            or abs(raw_sel['rerank_fid']-cmp['raw_archive_fid160'])>1e-7
            or abs(raw_sel['rerank_baseline_fid']-cmp['scores']['svd32']['fid'])>1e-7):
        raise ValueError('Development scores do not match the frozen comparisons')
    scores={k:v['fid'] for k,v in cmp['scores'].items()}
    passed=gate(scores)
    roles,unique=distinct(weights)
    for a,b in PAIRS:
        if (abs(scores[a]-scores[b]-cmp['contrasts'][a+'_minus_'+b]['fid']['delta'])>1e-9
                or roles[a]==roles[b] and scores[a]!=scores[b]):
            raise ValueError('Development contrast or physical alias mismatch')
    selection=dict(protocol_sha256=digest(OUT/'protocol.json'),implementation_sha256=digest(OUT/'implementation.json'),
        comparison160_sha256=digest(tied/'comparison160.json'),fit_sha256={k:digest(f/'fit_selection.json') for k,f in FITS.items()},
        checkpoint_sha256={k:digest(f/'frozen_scales.safetensors') for k,f in FITS.items()},development_fid=scores,gate_passed=passed,
        weights={k:sha_tensor(v) for k,v in weights.items()},role_to_arm=roles)
    record(OUT/'selection.json',selection,immutable=True)
    return passed,roles,unique


def png(arm,row):
    return OUT/'ordinary'/arm/(row['filename']+'.png')


def generate(pipe,ctrl,rows,schedule,run):
    receipts=[]
    for i,row in enumerate(rows):
        arms=schedule[row['id']]
        receipt=OUT/'rows'/(row['filename']+'.json')
        expected=dict(run=run,id=row['id'],seed=row['seed'],order=arms)
        complete=False
        if receipt.exists():
            saved=read(receipt)
            if any(saved[k]!=v for k,v in expected.items()) or set(saved['sha256'])!=set(arms):
                raise ValueError('Changed generation row receipt')
            complete=all(png(k,row).is_file() and digest(png(k,row))==saved['sha256'][k] for k in arms)
        if not complete:
            for k in arms:
                im=headtohead.ordinary(pipe,ctrl,k,row)
                path=png(k,row)
                path.parent.mkdir(parents=True,exist_ok=True)
                atomic_save_png(im,path)
            record(receipt,dict(**expected,sha256={k:digest(png(k,row)) for k in arms}))
        receipts.append(digest(receipt))
        if (i+1)%25==0:
            print('Ordinary scale confirmation',i+1,'/',len(rows),flush=True)
    return objhash(receipts)


def score(rows,labels,roles,arms,run,receipts,scoring,ev):
    banks,hashes={},{}
    with score_precision():
        for k in ['reference',*arms]:
            paths=[Path(r['reference_image']) if k=='reference' else png(k,r) for r in rows]
            cache=OUT/'features'/(k+'.npz')
            banks[k]=cache_features(cache,ev,rows,paths,scoring,dict(run=run,source=k,ordered_receipts_sha256=receipts))
            hashes[k]=digest(cache)
    real=banks.pop('reference')
    scores={k:fid_terms(x,real) for k,x in banks.items()}
    pairs={a+'_minus_'+b:paired_estimates(banks[roles[a]],banks[roles[b]],real,labels) for a,b in PAIRS}
    record(OUT/'fid.json',dict(run=run,count=len(rows),primary='tied_minus_svd32',role_to_arm=roles,physical_fid=scores,
        contrasts=pairs,feature_sha256=hashes,ordered_receipts_sha256=receipts),immutable=True)


def execute(rows,labels,spec):
    passed,roles,weights=freeze(spec)
    evidence=dict(protocol_sha256=digest(OUT/'protocol.json'),selection_sha256=digest(OUT/'selection.json'),role_to_arm=roles)
    if not passed:
        record(OUT/'completion.json',dict(**evidence,status='skipped_development_gate',ordinary_images=0,
               development_fid=read(OUT/'selection.json')['development_fid']),immutable=True)
        return
    exclusive()
    if torch.cuda.get_device_capability()!=(12,0) or '5090' not in torch.cuda.get_device_name():
        raise ValueError('Requires single RTX 5090 SM120')
    torch.set_num_threads(4)
    arms=list(weights)
    schedule=orders(rows,arms,'tied-scale/generation')
    record(OUT/'generation_order.json',schedule,immutable=True)
    refs=complete_references(rows)
    cache=encode_manifest('pixart',rows,encoder_override=str(T5))
    proof_rows=read(PARENT/'fit_manifest.json')[:2]
    record(OUT/'execution.json',dict(**evidence,implementation_sha256=digest(OUT/'implementation.json'),native_state=spec['native_state_fingerprint'],
           gpu=torch.cuda.get_device_name(),numeric=dict(matmul_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32),
           order_sha256=digest(OUT/'generation_order.json'),reference_archive_sha256=refs,reference_rows_sha256=objhash([digest(Path(r['reference_image'])) for r in rows]),
           embedding_sha256=objhash([digest(cache/(encoder_cache_key(r)+'.pt')) for r in rows+proof_rows])),immutable=True)
    run=digest(OUT/'execution.json')
    pipe=load_pipeline('pixart')
    replace_layers(pipe.transformer,STATE,'native')
    pipe.transformer.eval().requires_grad_(False)
    pipe.vae.eval().requires_grad_(False)
    if sha_tensor(canonical_scales(pipe))!=spec['original_scale_sha256']:
        raise ValueError('Live SVD32 native packed scales changed')
    ctrl={k:physical.InstalledScales(pipe,weights['svd32'],w) for k,w in weights.items() if k!='svd32'}
    ev=ImageEvaluator(device='cuda',batch_size=8)
    exact={}
    for arm,controller in ctrl.items():
        folder=OUT/'equivalence'/arm
        with patch.object(physical,'OUT',folder):
            physical.equivalence(pipe,controller,weights[arm],ev,proof_rows,run)
        exact[arm]=digest(folder/'deployment_equivalence.json')
    receipts=generate(pipe,ctrl,rows,schedule,run)
    score(rows,labels,roles,arms,run,receipts,spec['scoring'],ev)
    with patch.object(headtohead,'OUT',OUT):
        headtohead.benchmark(pipe,ctrl,arms,rows,run)
    record(OUT/'completion.json',dict(**evidence,run=run,status='measured',n=len(rows),ordinary_images=len(rows)*len(arms),
           unique_arms=len(arms),equivalence=exact,fid_sha256=digest(OUT/'fid.json'),latency_sha256=digest(OUT/'latency.json')),immutable=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true',help='Verify and register the protocol on CPU')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows,labels,spec=register()
        bind(spec)
        if not args.prepare:
            execute(rows,labels,spec)
