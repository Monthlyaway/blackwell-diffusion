"""Confirm two frozen FID step-selection rules by ordinary native PixArt deployment."""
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
import pixart_fid_kid_confirm400 as ordinary
from pixart_fid_kid_panel400 import orders
from pixart_last_step_fit import CONFIG, STATE, read, sha_tensor
from pixart_last_step_paired2000 import T5, objhash, paired_estimates
from pixart_oof_fid_step import select_step
from pixart_oof_panel400 import FIT, FULL, OUT, PARENT, register
from pixart_reference_confirm import exact_render
from pixart_terminal_gradient import digest, record
from pixart_terminal_packed import capture_packed
from pixart_terminal_up import canonical_up, pack_up, replay_up
from pixart_up_confirm import InstalledUp
from promote_pixart import complete_references
from run_experiments import state_fingerprint
from search_fid_features import cache_features, fid_terms
from single_image_io import atomic_save_png

BASE,TRAIN,OOF='svd32','training_minimum','cross_fitted_step'
ROLES=[BASE,TRAIN,OOF]
PAIRS=[(OOF,TRAIN),(OOF,BASE),(TRAIN,BASE)]


def bind(plan):
    pin=read(FIT/'preflight.json')
    parent=read(PARENT/'design.json')['design']
    native=read(CONFIG)
    scripts=Path(__file__).parent
    if (plan['arms']!=ROLES or pin['design_sha256']!=plan['training_fit_sha256'] or digest(FIT/'design.json')!=pin['design_sha256']
            or pin['full_frozen_sha256']!=digest(FULL/'frozen_up.safetensors') or digest(FULL/'fit_selection.json')!=plan['old_fit_lock_sha256']
            or plan['old_training_sha256']!=digest(FULL/'design.json') or plan['native_config_sha256']!=digest(CONFIG)
            or native['state_fingerprint']!=state_fingerprint(STATE) or native['execution_kind']!='native' or native['backend']!='native'
            or (native['denoising_steps'],native['resolution'],native['batch_size'])!=(20,1024,1)
            or native['encoder_provenance']!=embedding_provenance('pixart') or parent['deployed_model_files']!=pin['deployed_model_files']
            or any(digest(ROOT/'artifacts/models/pixart'/k)!=v for k,v in pin['deployed_model_files'].items())
            or any(digest(ROOT/'src/blackwell_quant'/k)!=v for k,v in native['runtime_sha256'].items())
            or any(digest(scripts/k)!=v for k,v in pin['sources'].items())):
        raise ValueError('Native configuration, model or preflight inputs disagree with the OOF protocol')
    files=[Path(__file__),*(scripts/k for k in ('pixart_oof_panel400.py','pixart_reference_confirm.py','pixart_up_confirm.py',
           'pixart_terminal_up.py','pixart_terminal_packed.py','pixart_fid_kid_confirm400.py','pixart_fid_kid_panel400.py',
           'pixart_last_step_paired2000.py','promote_pixart.py','pixart_bias_search.py')),ROOT/'scripts/search_fid_features.py',
           ROOT/'scripts/single_image_io.py',ROOT/'src/blackwell_quant/evaluation.py']
    proof=dict(protocol_sha256=digest(OUT/'protocol.json'),source_state=native['state_fingerprint'],preflight_sha256=digest(FIT/'preflight.json'),
        files={str(p.relative_to(ROOT)):digest(p) for p in files},generation_order_namespace='oof400/ordinary',
        equivalence='Before independent measurement verify two training prompts for each unique installed BF16 up matrix, including SVD32. '
                    'Use exact FF, terminal latent, decoded tensor and RGB for each replay of the same trajectory.',
        benchmark='Use the existing three-warmup ten-timed-prompt ordinary deployment benchmark, including full weight installation and restoration.')
    path=OUT/'implementation.json'
    if not path.exists() and any((FIT/k).exists() for k in ('fold0','fold1','fit_selection.json','comparison160.json')):
        raise ValueError('Bind this new implementation before fold training')
    record(path,proof,immutable=True)


def weights(plan):
    full,oof=[read(folder/'fit_selection.json') for folder in (FULL,FIT)]
    pin=read(FIT/'preflight.json')
    pre=digest(FIT/'preflight.json')
    candidates=pin['full400']
    fractions=[r['fraction'] for r in candidates]
    curves=[]
    fit_plan=read(FIT/'design.json')['design']
    fold_ids=fit_plan['fold_ids']
    for j in (0,1):
        folder=FIT/f'fold{j}'
        receipt=read(folder/'validation.json')
        direction=read(folder/'direction.json')
        if (receipt['run']!=pre or receipt['n']!=200 or digest(folder/'validation.json')!=oof['fold_receipts'][j]
                or receipt['direction_sha256']!=digest(folder/'direction.json') or direction['run']!=pre
                or receipt['heldout_ids_sha256']!=objhash(fold_ids[1-j]) or direction['fit_ids_sha256']!=objhash(fold_ids[j])
                or [s['weight'] for s in receipt['curve']]!=direction['candidate_sha256']):
            raise ValueError('OOF validation rows or physical fold proposals changed')
        curves.append(receipt['curve'])
    j,means=select_step(curves)
    train_losses=[r['fid'] for r in full['training']]
    k=int(np.argmin(train_losses))
    if (plan['training_fit_sha256']!=oof['design_sha256'] or pin['design_sha256']!=oof['design_sha256']
            or plan['original_up_sha256']!=candidates[0]['logical_sha256']
            or oof['preflight_sha256']!=pre or oof['fold_validation_curves']!=curves or oof['mean_heldout_fid200_to_2500']!=means
            or oof['fit_winner_index']!=j or oof['fraction']!=fractions[j] or oof['refit_full400']!=candidates[j]
            or oof['original']!=candidates[0] or oof['full_training_winner']!=candidates[k]
            or oof['logical_up_sha256']!=candidates[j]['logical_sha256'] or oof['packed_up_sha256']!=candidates[j]['packed_sha256']
            or full['design_sha256']!=plan['old_training_sha256'] or digest(FULL/'fit_selection.json')!=plan['old_fit_lock_sha256']
            or full['fit_winner_index']!=pin['full_training_winner'] or full['fit_winner_index']!=k or full['fraction']!=fractions[k]
            or [r['fraction'] for r in full['training']]!=fractions or [r['weight'] for r in full['training']]!=[r['logical_sha256'] for r in candidates]
            or not np.isfinite(train_losses).all() or not np.allclose(train_losses,[r['fid400_to_2500'] for r in candidates],rtol=0,atol=1e-7)):
        raise ValueError('Training freeze identities or held-out FID step rule changed')
    logical={}
    for folder,role,lock,index in [(FULL,TRAIN,full,k),(FIT,OOF,oof,j)]:
        path=folder/'frozen_up.safetensors'
        w=load_file(str(path),device='cpu')
        if (digest(path)!=lock['checkpoint_sha256'] or set(w)!={'logical_up','original_up'}
                or any(v.shape!=(1152,32) or v.dtype!=torch.bfloat16 or not v.isfinite().all() for v in w.values())
                or sha_tensor(w['original_up'])!=plan['original_up_sha256'] or sha_tensor(w['logical_up'])!=candidates[index]['logical_sha256']
                or sha_tensor(pack_up(w['logical_up']))!=candidates[index]['packed_sha256']
                or sha_tensor(pack_up(w['original_up']))!=candidates[0]['packed_sha256']):
            raise ValueError('Frozen logical or packed BF16 bytes differ')
        logical.setdefault(BASE,w['original_up'])
        logical[role]=w['logical_up']
    return logical


def aliases(logical):
    physical,role_to_arm,ids={},{},{}
    for k in ROLES:
        w=logical[k]
        arm=ids.setdefault(sha_tensor(w),k)
        if not torch.equal(physical.setdefault(arm,w),w):
            raise ValueError('Weight hash aliases different BF16 bytes')
        role_to_arm[k]=arm
    return role_to_arm,physical


def freeze(plan):
    logical=weights(plan)
    roles,physical=aliases(logical)
    record(OUT/'selection.json',dict(protocol_sha256=digest(OUT/'protocol.json'),implementation_sha256=digest(OUT/'implementation.json'),
        fit_locks={k:digest(f/'fit_selection.json') for k,f in [(OOF,FIT),(TRAIN,FULL)]},
        frozen_sha256={k:digest(f/'frozen_up.safetensors') for k,f in [(OOF,FIT),(TRAIN,FULL)]},role_to_arm=roles,
        weights={k:sha_tensor(w) for k,w in logical.items()}),immutable=True)
    return roles,physical


def png(k,row):
    return OUT/'ordinary'/k/(row['filename']+'.png')


def render(pipe,controllers,cohort,schedule,run):
    receipts=[]
    for i,r in enumerate(cohort):
        arms=schedule[r['id']]
        p=OUT/'rows'/(r['filename']+'.json')
        identity=dict(run=run,id=r['id'],seed=r['seed'],order=arms)
        ready=False
        if p.exists():
            saved=read(p)
            if any(saved[k]!=v for k,v in identity.items()) or set(saved['sha256'])!=set(arms):
                raise ValueError('Changed OOF deployment row order or identity')
            ready=all(png(k,r).is_file() and digest(png(k,r))==saved['sha256'][k] for k in arms)
        if not ready:
            for k in arms:
                im=ordinary.ordinary(pipe,controllers,k,r)
                path=png(k,r)
                path.parent.mkdir(parents=True,exist_ok=True)
                atomic_save_png(im,path)
            record(p,dict(**identity,sha256={k:digest(png(k,r)) for k in arms}))
        receipts.append(digest(p))
        if (i+1)%25==0:
            print('Ordinary OOF step',i+1,'/',len(cohort),flush=True)
    return objhash(receipts)


def score(rows,labels,roles,arms,run,receipts,scoring,ev):
    data,hashes={},{}
    with score_precision():
        for k in ['reference',*arms]:
            paths=[Path(r['reference_image']) if k=='reference' else png(k,r) for r in rows]
            p=OUT/'features'/(k+'.npz')
            data[k]=cache_features(p,ev,rows,paths,scoring,dict(run=run,source=k,ordered_receipts_sha256=receipts))
            hashes[k]=digest(p)
    ref=data.pop('reference')
    physical={k:fid_terms(x,ref) for k,x in data.items()}
    contrasts={a+'_minus_'+b:paired_estimates(data[roles[a]],data[roles[b]],ref,labels) for a,b in PAIRS}
    record(OUT/'fid.json',dict(run=run,n=len(rows),role_to_arm=roles,physical_fid=physical,contrasts=contrasts,
           primary=OOF+'_minus_'+TRAIN,ordered_receipts_sha256=receipts,feature_sha256=hashes),immutable=True)


def execute(rows,labels,plan):
    roles,physical=freeze(plan)
    arms=list(physical)
    schedule=orders(rows,arms,'oof400/ordinary')
    record(OUT/'generation_order.json',schedule,immutable=True)
    exclusive()
    if torch.cuda.get_device_capability()!=(12,0) or '5090' not in torch.cuda.get_device_name():
        raise ValueError('Requires native RTX 5090 SM120')
    torch.set_num_threads(4)
    ref=complete_references(rows)
    proof_rows=read(PARENT/'fit_manifest.json')[:2]
    cache=encode_manifest('pixart',rows+proof_rows,encoder_override=str(T5))
    record(OUT/'execution.json',dict(protocol_sha256=digest(OUT/'protocol.json'),selection_sha256=digest(OUT/'selection.json'),
           implementation_sha256=digest(OUT/'implementation.json'),state=read(CONFIG)['state_fingerprint'],gpu=torch.cuda.get_device_name(),
           numeric=dict(matmul_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32),
           order_sha256=digest(OUT/'generation_order.json'),reference_archive_sha256=ref,
           reference_rows_sha256=objhash([digest(Path(r['reference_image'])) for r in rows]),
           embedding_rows_sha256=objhash([digest(cache/(encoder_cache_key(r)+'.pt')) for r in rows+proof_rows])),immutable=True)
    run=digest(OUT/'execution.json')
    pipe=load_pipeline('pixart')
    replace_layers(pipe.transformer,STATE,'native')
    pipe.transformer.eval().requires_grad_(False)
    pipe.vae.eval().requires_grad_(False)
    if not torch.equal(canonical_up(pipe),physical[BASE]):
        raise ValueError('Deployed native original differs from trained weights')
    ctrl={k:InstalledUp(pipe,physical[BASE],w) for k,w in physical.items() if k!=BASE}
    ev=ImageEvaluator(device='cuda',batch_size=8)
    proof=OUT/'equivalence.json'
    expected=dict(run=run,checked={k:[r['id'] for r in proof_rows] for k in arms},exact=['native FF','latent','decoded','RGB'])
    if not proof.exists():
        for r in proof_rows:
            capture,im=capture_packed(pipe,r,20,1024)
            image,_=replay_up(pipe,capture,physical[BASE],ev)
            if not np.array_equal(np.asarray(image),np.asarray(im)):
                raise ValueError('Ordinary original differs from packed replay on its own realization')
            del capture
            for k,controller in ctrl.items():
                exact_render(controller,r,dict(logical_up=physical[k]),ev)
        record(proof,expected,immutable=True)
    elif read(proof)!=expected:
        raise ValueError('Changed deployment equivalence proof')
    receipts=render(pipe,ctrl,rows,schedule,run)
    score(rows,labels,roles,arms,run,receipts,plan['scoring'],ev)
    with patch.object(ordinary,'OUT',OUT):
        ordinary.benchmark(pipe,ctrl,arms,rows,run)
    record(OUT/'completion.json',dict(run=run,status='measured',n=len(rows),unique_arms=len(arms),ordinary_images=len(rows)*len(arms),
        role_to_arm=roles,protocol_sha256=digest(OUT/'protocol.json'),selection_sha256=digest(OUT/'selection.json'),
        equivalence_sha256=digest(proof),fid_sha256=digest(OUT/'fid.json'),latency_sha256=digest(OUT/'latency.json')),immutable=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        data=register()
        bind(data[2])
        if not args.prepare:
            execute(*data)
