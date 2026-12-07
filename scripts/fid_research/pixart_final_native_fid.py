"""Evaluate the promoted terminal FID optimizer against four frozen controls on a fresh MJHQ5000 panel."""
import argparse
from datetime import datetime, timezone
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file

from blackwell_quant.evaluation import ImageEvaluator
from blackwell_quant.runtime import ROOT,encode_manifest
from paired_fid_sensitivity import paired_sensitivity
from pixart_last_step_fit import read,sha_tensor
from pixart_scale_confirm import InstalledScales
from pixart_terminal_gradient import digest,record
from pixart_up_confirm import InstalledUp
import promote_pixart as controls
from search_fid_features import cache_features

DATA=ROOT/'results/pixart'
OUT=DATA/'terminal_fid_final5000_v1'
METHODS={
    'up': ('fullpanel_up_fid400_v1','fullpanel_up_confirm800_v1','up'),
    'scale': ('terminal_scale_fid100_v1','terminal_scale_confirm800_v1','scales'),
    'shrink': ('fullpanel_shrunk_fid400_v1','shrunk_up_confirm800_v1','up'),
    'validation_step': ('validated_fid_step_v1','validated_fid_step_confirm800_v1','up'),
}


def prepare():
    protocol=read(controls.PROTOCOL)
    rows=controls.panel_rows(protocol,'final5000')
    spec=dict(controls_protocol_sha256=digest(controls.PROTOCOL),control_configs=protocol['control_config_hashes'],
        final_manifest_sha256=protocol['working_sets']['final5000']['sha256'],counts=[len(rows),1024,20],guidance=4.5,
        choices={k:dict(fit_sha256=digest(DATA/fit/'design.json'),confirm_sha256=digest(DATA/conf/'preregistration.json'),
                        state=state) for k,(fit,conf,state) in METHODS.items()},
        choice_order=list(METHODS),choice='If both same-prefix and deployed FID800 improve and candidate/SVD '
        'median latency is at most 1.05, rank by ordinary deployed FID800 minus its own native SVD32. '
        'Take exactly one winner to final5000; exact ties follow choice order. No tuning on final5000.',
        known_at_registration='The FID400 fit winner and FID100 scale winner already missed FID160. '
            'The validation-selected step passed its FID160 selection. No candidate FID800 scores yet at registration.',
        generator='Standard deployed step-20 switching, ordinary trajectories, batch one. No shared-prefix replay.',
        uncertainty='Paired candidate minus each named control, 10 equal delete groups, PCG64(20261207), t(9).',
        timing='Measured ten synchronized complete ordinary generations per arm after three warmups, same prompts and seeds.',
        data_use='Final panel is the new category-balanced MJHQ5000, independent of search and confirmation. '
            'Five physical arms if promoted: learned update, custom SVD32, SVD32+GPTQ, prior I7 and BF16.',
        driver_sha256=digest(Path(__file__)),deployment_code={p:digest(Path(__file__).with_name(p)) for p in
            ('promote_pixart.py','pixart_up_confirm.py','pixart_scale_confirm.py')})
    path=OUT/'protocol.json'
    if path.exists():
        if read(path)['design']!=spec:
            raise ValueError('Final protocol changed')
    else:
        if (OUT/'selection.json').exists() or any((DATA/conf/'fid.json').exists() for _,conf,_ in METHODS.values()):
            raise ValueError('Register before observing FID800 scores')
        record(path,dict(registered_utc=datetime.now(timezone.utc).isoformat(),design=spec),immutable=True)
    return rows,protocol


def choose():
    checked={}
    eligible={}
    for name,(fit,conf,state) in METHODS.items():
        experiment=DATA/conf
        outcome=read(experiment/'completion.json')
        selection=read(DATA/fit/'selection.json')
        base=dict(confirmation_sha256=digest(experiment/'completion.json'), selection_sha256=digest(DATA/fit/'selection.json'),
                  checkpoint_sha256=digest(DATA/fit/('frozen_'+state+'.safetensors')))
        if (outcome['selection_sha256']!=base['selection_sha256']
                or outcome['preregistration_sha256']!=digest(experiment/'preregistration.json')
                or selection['checkpoint_sha256']!=base['checkpoint_sha256'] or outcome['checkpoint_sha256']!=base['checkpoint_sha256']):
            raise ValueError('Candidate identity or confirmation changed')
        checked[name]=base
        if not selection['run_independent']:
            if outcome['status']!='not_advanced' or outcome['rendered_triples']!=0:
                raise ValueError('Invalid FID160 non-advancement')
            continue
        if outcome['status']!='measured' or outcome['rendered_triples']!=800:
            raise ValueError('Missing full confirmation on 800 rows')
        q,t=(read(experiment/f) for f in ('fid.json','latency.json'))
        if (q['n']!=800 or outcome['fid_sha256']!=digest(experiment/'fid.json')
                or outcome['latency_sha256']!=digest(experiment/'latency.json')):
            raise ValueError('Confirmation measurements changed')
        scores=q['scores']; times=t['median_seconds']
        p=scores['paired_last_step']['fid']-scores['original']['fid']
        d=scores['ordinary_last_step']['fid']-scores['original']['fid']
        ratio=times['ordinary_last_step']/times['original']
        gate=bool(p<0 and d<0 and ratio<=1.05)
        if (not np.isfinite([p,d,ratio]).all() or ratio<=0
                or gate!=outcome['eligible_for_larger_final']):
            raise ValueError('Publication-panel promotion gate differs')
        checked[name].update(paired_delta=p,deployed_delta=d,latency_ratio=ratio,eligible=gate)
        if gate:
            eligible[name]=d
    best=min(eligible,key=eligible.get,default=None)
    lock=dict(protocol_sha256=digest(OUT/'protocol.json'),winner=best,source_measurements=checked)
    record(OUT/'selection.json',lock,immutable=True)
    return best


def measure(rows,protocol,best):
    controls.exclusive()
    torch.set_num_threads(4)
    configs={k:controls.parent_config(protocol,k) for k in protocol['control_config_hashes']}
    archive=controls.complete_references(rows)
    embedding_dir=encode_manifest('pixart',rows,encoder_override=ROOT/'artifacts/models/flux/text_encoder_2')
    from blackwell_quant.runtime import encoder_cache_key
    import hashlib
    embed=hashlib.sha256()
    for row in rows:
        embed.update(bytes.fromhex(digest(embedding_dir/(encoder_cache_key(row)+'.pt'))))
    scoring=controls.policy()
    record(OUT/'design.json',dict(selection_sha256=digest(OUT/'selection.json'),archive_sha256=archive,
           embeddings_sha256=embed.hexdigest(),scoring=scoring,model='pixart',winner=best,
           gpu=torch.cuda.get_device_name()),immutable=True)
    ev=ImageEvaluator(device='cuda',batch_size=8)
    with controls.score_precision():
        real=cache_features(OUT/'real.npz',ev,rows,[Path(r['reference_image']) for r in rows],scoring,{'source':'MJHQ'})
    fit,_,key=METHODS[best]
    saved=load_file(str(DATA/fit/('frozen_'+key+'.safetensors')),device='cpu')
    cls=InstalledScales if key=='scales' else InstalledUp
    ctrl=None

    def deploy(pipe,model,row,resolution,steps):
        nonlocal ctrl
        if (model,resolution,steps)!=('pixart',1024,20):
            raise ValueError('Final deployed settings changed')
        if ctrl is None:
            ctrl=cls(pipe,saved['original_'+key],saved['logical_'+key])
        if ctrl.pipe is not pipe:
            raise ValueError('Deployed controller bound to another pipeline')
        return ctrl.render('ordinary_last_step',row)

    with patch.object(controls,'generate_one',deploy):
        candidate=controls.evaluate_arm(OUT,'fid_update',configs['svd_iter_r32'],None,rows,ev,scoring,real)
    del ctrl
    facts={}
    for label,cfg in configs.items():
        feature=controls.evaluate_arm(OUT,label,cfg,None,rows,ev,scoring,real)
        stats=paired_sensitivity(candidate,feature,real,groups=10,seed=20261207)
        c,t=read(OUT/label/'fid.json'),read(OUT/label/'latency.json')
        primary=read(OUT/'fid_update/fid.json')
        if max(abs(stats['full']['candidate']-primary['fid']),abs(stats['full']['control']-c['fid']))>1.e-5:
            raise ValueError('Independent final FID formulations differ')
        facts[label]=dict(fid=c['fid'],median_seconds=t['median_seconds'],delta=stats['full']['difference'],
                          unadjusted_paired_t95=stats['approximate_t95'],features_sha256=c['features_sha256'])
    result=read(OUT/'fid_update/fid.json')
    timing=read(OUT/'fid_update/latency.json')
    record(OUT/'completion.json',dict(status='measured',count=len(rows),winner=best,fid=result['fid'],
           median_seconds=timing['median_seconds'],features_sha256=result['features_sha256'],controls=facts,
           physical_state_sha256=sha_tensor(saved['logical_'+key]),selection_sha256=digest(OUT/'selection.json')),
           immutable=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    a=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows,protocol=prepare()
        if not a.prepare:
            best=choose()
            if best is None:
                record(OUT/'completion.json',dict(status='not_advanced',count=0,winner=None,
                       selection_sha256=digest(OUT/'selection.json')),immutable=True)
            else:
                measure(rows,protocol,best)
