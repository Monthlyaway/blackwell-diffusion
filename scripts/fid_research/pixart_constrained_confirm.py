"""Deploy the pre-frozen reconstruction-constrained FID step if it improves training and development FID."""
import argparse
from datetime import datetime, timezone
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import ImageEvaluator
from blackwell_quant.runtime import ROOT, encoder_cache_key, load_pipeline, replace_layers
from confirm_pixart_terminal import policy, verified_bank
from pixart_bias_search import score_precision
from pixart_constrained_replay import LOCAL, OUT as REPLAY, frozen
import pixart_fid_kid_confirm400 as comparison
from pixart_fid_kid_panel400 import OUT as PEERS
from pixart_last_step_fit import CONFIG, STATE, read, sha_tensor
from pixart_last_step_paired2000 import groups, objhash, paired_estimates
import pixart_reference_confirm as intervention
from pixart_terminal_gradient import digest, record
from pixart_terminal_up import canonical_up
from pixart_up_confirm import InstalledUp
from run_experiments import state_fingerprint
from search_fid_features import cache_features, fid_terms

OUT = LOCAL/'ordinary_confirm400'


def register():
    original, selected = frozen()
    protocol_file, manifest = PEERS/'protocol.json', PEERS/'manifest.json'
    protocol, rows = read(protocol_file)['design'], read(manifest)
    if (digest(manifest)!=protocol['manifest_sha256'] or len(rows)!=400 or protocol['scoring']!=policy()
            or protocol['original_up_sha256']!=sha_tensor(original) or torch.equal(original,selected)
            or objhash(groups(rows).tolist())!=protocol['delete_labels_sha256']):
        raise ValueError('Independent scoring rows or physical baseline changed')
    design = dict(parent_protocol_sha256=digest(protocol_file),manifest_sha256=digest(manifest),
        replay_design_sha256=digest(REPLAY/'design.json'), checkpoint_sha256=digest(LOCAL/'frozen_up.safetensors'),
        original_sha256=sha_tensor(original), selected_sha256=sha_tensor(selected), source=digest(CONFIG),
        native_state=read(CONFIG)['state_fingerprint'], scoring=policy(),
        gate='Run only when fixed-real-2500 FID400 on the fitting prefixes and matched FID160 on '
             'development both strictly improve over original by >1e-6. Never select a different weight.',
        primary='Ordinary deployed constrained minus ordinary SVD32 FID400 on the registered FID/KID '
                'panel. Report comparisons against both prior ordinary trained arms and balanced paired t(9) '
                'intervals. Reuse raw parent controls. Time constrained and original together after 3 warmups '
                'on 10 prompts, same timing scope as the other ordinary arms.',
        data_use='Registration after physical weight freezing but before constrained training/development '
                 'image scores and before the FID/KID independent scores; none of these scores set the gate.',
        code={p.name:digest(p) for p in (Path(__file__),Path(intervention.__file__),Path(comparison.__file__),
                 Path(__file__).with_name('pixart_constrained_replay.py'))})
    path=OUT/'protocol.json'
    if path.exists():
        if read(path)['design']!=design:
            raise ValueError('The frozen constrained update or evaluation design changed')
    else:
        if any(p.exists() for p in (REPLAY/'scores.json',PEERS/'fid.json',PEERS/'features',OUT/'execution.json')):
            raise ValueError('Register this transfer before evaluating either image panel')
        record(path,dict(registered_utc=datetime.now(timezone.utc).isoformat(),design=design),immutable=True)
    return rows, original, selected, design


def execute(rows, original, selected, design):
    images = read(REPLAY/'scores.json')
    if images['design_sha256']!=design['replay_design_sha256'] or (images['fit']['count'],images['development']['count'])!=(400,160):
        raise ValueError('Changed constrained candidate or development measurements')
    training = images['fit']['fixed_real']['fid']['delta']
    dev = images['development']['matched']['fid']['delta']
    if not np.isfinite([training,dev]).all():
        raise ValueError('Nonfinite transfer decision')
    identity=dict(protocol_sha256=digest(OUT/'protocol.json'),replay_sha256=digest(REPLAY/'scores.json'),
                  fixed_real_training_delta=training,matched_development_delta=dev)
    if max(training,dev)>=-1.e-6:
        record(OUT/'completion.json',dict(**identity,status='not_advanced',new_images=0),immutable=True)
        return
    end, score = read(PEERS/'completion.json'),read(PEERS/'fid.json')
    run = digest(PEERS/'execution.json')
    execution = read(PEERS/'execution.json')
    if (end['status']!='measured' or end['run']!=run or score['run']!=run or end['fid_sha256']!=digest(PEERS/'fid.json')
            or end['protocol_sha256']!=design['parent_protocol_sha256'] or execution['source']!=design['source']
            or execution['state']!=state_fingerprint(STATE) or execution['state']!=design['native_state']):
        raise ValueError('Invalid measured native controls')
    source=dict(**design['scoring'],run=run,ordered_receipts_sha256=score['ordered_receipts_sha256'])
    arrays={}
    for key in ['reference',*['ordinary/'+v for v in dict.fromkeys(score['role_to_arm'].values())]]:
        path=PEERS/'features'/(key+'.npz')
        files=([Path(r['reference_image']) for r in rows] if key=='reference'
               else [PEERS/key/(r['filename']+'.png') for r in rows])
        if digest(path)!=score['feature_sha256'][key]:
            raise ValueError('Changed frozen native feature bank')
        arrays[key]=verified_bank(path,rows,files,dict(source,source=key))
    exclusive()
    torch.set_num_threads(4)
    settings=dict(matmul_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32)
    cache = ROOT/'artifacts/embeddings/pixart'
    if (torch.cuda.get_device_capability()!=(12,0) or settings!=execution['numeric'] or
            objhash([digest(cache/(encoder_cache_key(r)+'.pt')) for r in rows])!=execution['ordered_embedding_sha256']):
        raise ValueError('Native device, numeric settings or embeddings changed')
    record(OUT/'execution.json',dict(**identity,parent_run=run,parent_completion_sha256=digest(PEERS/'completion.json'),
            numeric=settings,gpu=torch.cuda.get_device_name()),immutable=True)
    own_run=digest(OUT/'execution.json')
    pipe=load_pipeline('pixart')
    replace_layers(pipe.transformer,STATE,'native')
    if not torch.equal(canonical_up(pipe),original):
        raise ValueError('Native control weights differ')
    ctrl=InstalledUp(pipe,original,selected)
    ev=ImageEvaluator(device='cuda',batch_size=8)
    with patch.object(intervention,'OUT',OUT):
        files, receipts=intervention.render(rows,ctrl,dict(original_up=original,logical_up=selected),ev,own_run)
    with score_precision():
        candidate=cache_features(OUT/'features.npz',ev,rows,files,design['scoring'],
                            dict(run=own_run,source='constrained',ordered_receipts_sha256=receipts))
    reference=arrays['reference']
    contrasts={}
    for name,arm in score['role_to_arm'].items():
        key='ordinary/'+arm
        if abs(fid_terms(arrays[key],reference)['fid']-score['physical_fid'][key]['fid'])>1.e-7:
            raise ValueError('Reference and baseline do not reproduce previous FID')
        contrasts[name]=paired_estimates(candidate,arrays[key],reference,groups(rows))
    record(OUT/'fid.json',dict(run=own_run,n=len(rows),candidate=fid_terms(candidate,reference),
           contrasts=contrasts,feature_sha256=digest(OUT/'features.npz')),immutable=True)
    with patch.object(comparison,'OUT',OUT):
        comparison.benchmark(pipe,{'constrained':ctrl},['svd32','constrained'],rows,own_run)
    record(OUT/'completion.json',dict(**identity,status='measured',new_images=len(rows),run=own_run,
           fid_sha256=digest(OUT/'fid.json'),latency_sha256=digest(OUT/'latency.json')),immutable=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        data=register()
        if not args.prepare:
            execute(*data)
