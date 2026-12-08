"""Replay frozen text-conditioned NVFP4 gains on paired ordinary FLUX.1-schnell images."""
import argparse
from datetime import datetime, timezone
import fcntl
from inspect import getfile
import json
import os
from pathlib import Path

import numpy as np
import torch

from audit_next_round_data import lexical
from blackwell_quant.research import flux_dev
from blackwell_quant.runtime import encoder_cache_key
from compare_flux_supervisors import CUSTOM, label, read, read_feature, row_hash
import flux_dev_prompt_gain_fid as dev
import flux_prompt_response as policy
from paired_fid_sensitivity import paired_sensitivity
from pixart_trajectory_metric import training_reference
from sana_mjhq_channel_optimizer import save_bank
from search_fid_features import digest, fid_terms
from search_flux_gains import source_metadata
from verify_deployment_table import gaussian_fid

ROOT, DEV = dev.ROOT, dev.OUT
SEARCH = ROOT/'results/flux/direct_fid_gains_v1'
CHECK = ROOT/'results/flux/supervisor_comparison256'
OUT = ROOT/'results/flux/prompt_gain_transfer_v1'
POINTS = dev.POINTS
GROUP_SEED = 20261206
require, rel, store = dev.require, dev.rel, dev.store_result


def registered():
    design = read(SEARCH/'design.json')
    rows = {}
    for name, n in [('search',128),('confirm',256)]:
        source = design[name]
        path = Path(source['path'])
        panel = read(path)
        require(len(panel) == n and digest(path) == source['sha256'] and
                row_hash(panel) == source['selected_rows_sha256'] and
                [digest(Path(r['reference_image'])) for r in panel] == source['reference_image_sha256'],
                'Different prompt panel, order or reference bytes')
        rows[name] = panel
    for field in (lambda r:r['id'], lambda r:lexical(r['prompt']), lambda r:digest(Path(r['reference_image']))):
        require({field(r) for r in rows['search']}.isdisjoint(field(r) for r in rows['confirm']),
                'Search and confirmation panels overlap')
    require((design['model'],design['train_base'],design['steps'],design['guidance'],design['resolution'],
             design['text_length'],design['batch_size']) == ('schnell','custom',4,0.,1024,256,1), 'Wrong schnell deployment')
    imported = read(DEV/'selection.json')
    proof = read(DEV/'train_verification.json')
    require(proof['sha256'][rel(DEV/'selection.json')] == digest(DEV/'selection.json')
            and imported['protocol'] == digest(DEV/'protocol.json')
            and imported['winner'] == proof['winner'] == 'adaptive'
            and imported['sources'] == digest(DEV/'train_sources.json')
            and read(DEV/'protocol.json')['plan']['train_rows_sha256'] == row_hash(rows['search']),
            'Different dev training model or prompts')
    files = [SEARCH/'design.json',SEARCH/'rounds/0.json',SEARCH/'confirmation.json',CHECK/'design.json',
             CHECK/'confirmation.json', DEV/'selection.json',DEV/'train_verification.json',DEV/'train_sources.json',
             DEV/'protocol.json',dev.LARGE/'manifest.json',dev.LARGE/'real_fit2500.json',
             Path(design['search']['path']), Path(design['confirm']['path']), Path(__file__), Path(policy.__file__),
             Path(getfile(dev.row_evidence)),Path(getfile(training_reference)),Path(getfile(paired_sensitivity)),
             Path(getfile(gaussian_fid)),Path(getfile(policy.FixedReference))]
    plan = dict(sources={rel(p):digest(p) for p in files}, real2500=read(DEV/'protocol.json')['plan']['real2500'],
                points=POINTS, seed=GROUP_SEED, delete_groups=8,
                fit='Fit the dev estimator without hyperparameter changes on the original 128 schnell native unit and '
                    'FF*1.0625 image banks versus fixed real2500. Select unit, challenger or adaptive using full '
                    'FID of the four out-of-fold decisions, then refit the linear response on all rows. Freeze '
                    'the unchanged dev and fitted schnell models and both overall choices before computing new routed scores.',
                primary='On the existing separate confirm256 panel, predict routes from the cached schnell CLIP '
                        'pooled embedding. Compare actual native unit, challenger, official external checkpoint, '
                        'dev and local adaptive policies, and both selected policies. Compute ordinary matched 256-image FID. '
                        'Eight seeded equal groups delete the same generated and real rows for every contrast. '
                        'Prior static endpoint scores on this panel were public. No new inference or latency measurement.')
    p = OUT/'protocol.json'
    if p.is_file():
        require(read(p)['plan'] == plan, 'Changed transfer protocol or implementation')
    else:
        require(not any((OUT/(k+'.json')).exists() for k in ('selection','routes','outcome')), 'Register first')
        store(p,dict(registered_utc=datetime.now(timezone.utc).isoformat(),plan=plan))
    return design, rows, imported


def embeddings(rows, design):
    encoder = design['source']['official']['encoder_provenance']
    data = []
    for r in rows:
        p = ROOT/'artifacts/embeddings/flux'/(encoder_cache_key(r)+'.pt')
        state = torch.load(p,map_location='cpu',weights_only=True)
        values = state['kwargs']
        require(state['prompt'] == r['prompt'] and state['model'] == 'flux'
                and state['encoder_provenance_sha256'] == encoder['sha256']
                and values['pooled_prompt_embeds'].shape == (1,768) and values['prompt_embeds'].shape == (1,256,4096)
                and all(v.dtype == torch.bfloat16 for v in values.values()),'Wrong schnell cached prompt or encoding')
        data.append(values['pooled_prompt_embeds'][0].float().numpy())
    x = np.stack(data)
    require(np.isfinite(x).all(),'Nonfinite text vectors')
    return x


def compare_encoders(rows, values, imported_plan):
    # Match actual pooled values even when the 256-token and 512-token T5 encodings differ.
    reference = dev.embedding_bank(rows,imported_plan['encoder'])
    diff = values.astype(np.float64) - reference
    return dict(n=len(rows), per_row_equal=np.equal(values,reference).all(1).tolist(),
                exact_rows=int(np.equal(values,reference).all(1).sum()), max_abs=float(np.max(np.abs(diff))),
                relative_l2=float(np.linalg.norm(diff)/np.linalg.norm(reference)),
                schnell_sha256=dev.tensor_hash(values), dev_sha256=dev.tensor_hash(reference))


def load_images(split, rows, design, x):
    train = split=='train'
    tag = 'search' if train else 'confirm'
    if train:
        first = read(SEARCH/'rounds/0.json')['realized_search_scores']
        sources = {k:next(s for s in first if s['gains']==p and s['control']=='custom')['features_sha256']
                   for k,p in POINTS.items()}
        refhash = first[0]['ref_features_sha256']
    else:
        published = read(CHECK/'confirmation.json')
        roles = published['roles']
        sources = {k:roles[v]['feature_sha256'] for k,v in
                   [('unit','custom_unit'),('challenger','radius_adjusted'),('official','official')]}
        refhash = published['reference_sha256']
    folders = {a:(CHECK if not train and a=='challenger' else SEARCH) for a in sources}
    reference = SEARCH/tag/'real.npz'
    feature_paths = {'reference':reference}
    locations = {'reference':[Path(r['reference_image']) for r in rows]}
    real, meta = read_feature(reference,rows,refhash,design['feature_policy'])
    require(meta['image_hashes'] == [digest(p) for p in locations['reference']], 'Different matched real image bytes')
    banks = {'reference':real}
    receipts = {}
    for arm,origin in folders.items():
        point = POINTS['unit' if arm=='official' else arm]
        control = 'official' if arm=='official' else 'custom'
        folder = origin/control/tag/label(point)
        cfgpath = folder/'config.json'
        cfg = read(cfgpath)
        require(read(folder/'manifest.json') == rows and cfg['gains'] == point and cfg['control'] == control
                and cfg['design_sha256'] == digest(origin/'design.json') and cfg['execution_kind']=='native'
                and cfg['denoising_steps']==4 and cfg['generation_batch_size']==1 and cfg['guidance']==0
                and cfg['resolution']==1024 and cfg['max_sequence_length']==256
                and cfg['encoder_provenance']==design['source']['official']['encoder_provenance'],
                'Different native generator or prompt order')
        logs = [json.loads(line) for line in (folder/'samples.jsonl').read_text().splitlines()]
        require(len(logs)==len(rows) and {(t['filename'],t['seed']) for t in logs}=={(r['filename'],r['seed']) for r in rows}
                and all(t['seconds']>0 and t['includes_capture_hooks'] is False for t in logs),
                'Incomplete native image records')
        loc = [folder/'images'/(r['filename']+'.png') for r in rows]
        fp = folder/'features.npz'
        bank, meta = read_feature(fp,rows,sources[arm],dict(**design['feature_policy'],config_sha256=digest(cfgpath)))
        require(meta['image_hashes']==[digest(p) for p in loc], 'Different generated PNGs')
        score=read(folder/'fid.json')
        # A separate CUDA extraction for a donor session can move the last feature bits.
        # Authenticate that donor against its own stored FID and every holdout endpoint against the common reference.
        donor_real, donor_meta=read_feature(origin/tag/'real.npz',rows,score['ref_features_sha256'],design['feature_policy'])
        require(score['gains']==point and score['features_sha256']==sources[arm] and
                donor_meta['image_hashes']==[digest(p) for p in locations['reference']] and
                abs(gaussian_fid(bank,donor_real)-score['fid'])<1e-7,'Unreproducible donor endpoint FID')
        if not train:
            role={'unit':'custom_unit','challenger':'radius_adjusted','official':'official'}[arm]
            require(abs(gaussian_fid(bank,real)-roles[role]['fid'])<1e-7,'Different common-reference endpoint FID')
        banks[arm], feature_paths[arm], locations[arm] = bank,fp,loc
        receipts[arm] = {rel(p):digest(p) for p in (cfgpath,folder/'fid.json',folder/'samples.jsonl',folder/'manifest.json')}
    source = OUT/(split+'_sources.json')
    archive = OUT/(split+'_features.npz')
    save_bank(archive,ids=np.asarray([r['id'] for r in rows]),pooled_clip=x,**banks)
    store(source,dict(panel=row_hash(rows),archive=rel(archive),archive_sha256=digest(archive),
                      physical_feature_banks={a:dict(path=rel(p),sha256=digest(p)) for a,p in feature_paths.items()},
                      receipts=receipts,rows=dev.row_evidence(rows,x,banks,locations)))
    return banks,digest(source)


def fit(design, panels, imported):
    rows=panels['search']
    require(source_metadata('schnell',CUSTOM)==design['source'], 'Different native SVD32 or official weight source')
    x=embeddings(rows,design)
    imported_plan=read(DEV/'protocol.json')['plan']
    enc=compare_encoders(rows,x,imported_plan)
    with np.load(DEV/'train_features.npz',allow_pickle=False) as dev_bank:
        require(dev_bank['ids'].tolist()==[r['id'] for r in rows] and
                dev.tensor_hash(dev_bank['pooled_clip'])==enc['dev_sha256'],'Dev model used different CLIP conditions')
    banks,source=load_images('train',rows,design,x)
    y=training_reference(panels['search']+panels['confirm'])
    require(digest(dev.LARGE/'features.npz')==imported_plan['real2500'],'Changed large fit reference')
    local=policy.fit(x,banks['unit'],banks['challenger'],y,[r['id'] for r in rows])
    store(OUT/'selection.json',dict(protocol=digest(OUT/'protocol.json'),training_sources=source,local=local,
          dev_selection=digest(DEV/'selection.json'),dev_winner=imported['winner'],dev_model=imported['model'],
          shared_train_clip=enc,physical=design['source']['custom']['state_fingerprint'],
          official=design['source']['official']['native_checkpoint_sha256'],dev_checkpoint=imported_plan['checkpoint']))


def select_mask(winner, adaptive):
    if winner=='adaptive':
        return adaptive
    require(winner in ('unit','challenger'),'Unknown frozen policy')
    return np.full(len(adaptive),winner=='challenger',dtype=bool)


def holdout(design, panels):
    choice=read(OUT/'selection.json')
    require(choice['protocol']==digest(OUT/'protocol.json') and choice['dev_selection']==digest(DEV/'selection.json')
            and choice['training_sources']==digest(OUT/'train_sources.json'),'Different frozen models')
    rows=panels['confirm']
    x=embeddings(rows,design)
    ids=[r['id'] for r in rows]
    dev_mask=policy.predict(choice['dev_model'],x)
    local_mask=policy.predict(choice['local']['model'],x)
    enc=compare_encoders(rows,x,read(DEV/'protocol.json')['plan'])
    rfile=OUT/'routes.json'
    store(rfile,dict(selection=digest(OUT/'selection.json'),ids=ids,local_adaptive=local_mask.tolist(),
                     dev_adaptive=dev_mask.tolist(),shared_holdout_clip=enc))
    banks,source=load_images('holdout',rows,design,x)
    routes=dict(local_adaptive=local_mask,dev_adaptive=dev_mask,
                local_selected=select_mask(choice['local']['winner'],local_mask),
                dev_selected=select_mask(choice['dev_winner'],dev_mask))
    methods={a:banks[a] for a in ('unit','challenger','official')}
    methods.update({k:dev.routed(banks,mask) for k,mask in routes.items()})
    real=banks['reference']
    scores={a:fid_terms(v,real)['fid'] for a,v in methods.items()}
    require(all(abs(v-gaussian_fid(methods[a],real))<1e-7 for a,v in scores.items()),'Routed FID mismatch')
    pairs=[(a,b) for a in ('local_adaptive','dev_adaptive') for b in ('unit','challenger','official')]
    pairs.append(('dev_adaptive','local_adaptive'))
    paired={a+'_minus_'+b:paired_sensitivity(methods[a],methods[b],real,8,GROUP_SEED) for a,b in pairs}
    store(OUT/'outcome.json',dict(sources=source,routes=digest(rfile),selection=digest(OUT/'selection.json'),
          scores=scores,paired=paired,n=len(rows),new_images=0,conditional_latency=None,
          count_challenger={k:int(mask.sum()) for k,mask in routes.items()},different_routes=int(np.sum(dev_mask!=local_mask))))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['register','fit','holdout'])
    stage=cli.parse_args().stage
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU-only archive experiment')
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        design,panels,imported=registered()
        if stage=='fit':
            fit(design,panels,imported)
        elif stage=='holdout':
            holdout(design,panels)
