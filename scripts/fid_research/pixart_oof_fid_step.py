"""Choose the native PixArt up step by two-fold held-out FID200 against 2,500 fixed references."""
import argparse
from datetime import datetime, timezone
import fcntl
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch

from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import ImageEvaluator
from blackwell_quant.runtime import ROOT, load_pipeline, replace_layers
from paired_fid_sensitivity import feature_data, paired_sensitivity
from pixart_fid_cotangent import fid_cotangent
from pixart_large_real_fit import CACHE, OUT as FULL, PARENT, REAL, real_bank
from pixart_last_step_fit import BANK, LAYER, STATE, read, sha_tensor
from pixart_last_step_paired2000 import objhash
from pixart_scale_fit import checked_prefixes
from pixart_shrunk_fid import direction
from pixart_terminal_gradient import checked_checkpoint, digest, load_tensors, record, save_tensors
from pixart_terminal_up import canonical_up, pack_up, replay_up, up_vjp
from pixart_up_fit import FRACTIONS
from search_fid_features import fid_terms


OUT = FULL.parent/'large_real_oof_fid_step_v1'
OBS = FULL.parent/'large_real_fid_kid_confirm400_v1/objective_transfer.json'
SEED = 20261207013
SIZE = 200


def split_rows(panel):
    if len(panel)!=2*SIZE or len({r['id'] for r in panel})!=2*SIZE:
        raise ValueError('Expected 400 different training rows')
    cats = sorted({r['category'] for r in panel})
    if len(cats)!=10:
        raise ValueError('Expected ten MJHQ categories')
    rng = np.random.default_rng(SEED)
    fold = np.full(len(panel),-1,int)
    for cat in cats:
        ix = [i for i,r in enumerate(panel) if r['category']==cat]
        if len(ix)!=40:
            raise ValueError('Expected 40 training prompts per category')
        by_id = sorted(ix,key=lambda i:panel[i]['id'])
        for j,i in enumerate(rng.permutation(by_id)):
            fold[i] = j//20
    halves = [np.flatnonzero(fold==j).tolist() for j in (0,1)]
    if [len(h) for h in halves]!=[SIZE,SIZE] or set(halves[0])&set(halves[1]):
        raise ValueError('Overlapping folds')
    return halves


def register():
    parent = read(PARENT/'design.json')['design']
    prior = read(FULL/'design.json')['design']
    train,dev = (read(PARENT/n) for n in ('fit_manifest.json','rerank_manifest.json'))
    halves = split_rows(train)
    if (prior['parent']!=digest(PARENT/'design.json') or prior['training']!=digest(PARENT/'fit_manifest.json')
            or prior['development']!=digest(PARENT/'rerank_manifest.json') or prior['fractions']!=list(FRACTIONS)
            or len(dev)!=160 or len({r['id'] for r in train+dev})!=560
            or any(prior['source'][f]!=digest(Path(__file__).with_name(f)) for f in prior['source'])
            or read(OBS)['completion_sha256']!=digest(OBS.parent/'completion.json')
            or read(OBS)['training_real_sha256']!=digest(CACHE)):
        raise ValueError('Changed parent FID400 or transfer evidence')
    folds = [[train[i]['id'] for i in h] for h in halves]
    plan = dict(training_sha256=prior['training'],development_sha256=prior['development'],
                full_protocol_sha256=digest(FULL/'design.json'),prefix_protocol_sha256=prior['parent'],
                full_direction_sha256=digest(FULL/'direction.json'),full_selection_sha256=digest(FULL/'fit_selection.json'),
                full_development_sha256=digest(FULL/'selection.json'),source_observation_sha256=digest(OBS),
                reference_protocol_sha256=prior['real_protocol_sha256'],reference_features_sha256=digest(CACHE),
                matched_reference_sha256=parent['original_real_bank_sha256'],original_up_sha256=prior['original_up_sha256'],
                settings=prior['settings'],fractions=list(FRACTIONS),seed=SEED,fold_ids=folds,
                split='PCG64 seeded permutation of IDs sorted within each sorted MJHQ category. First 20 train in '
                      'fold 0; other 20 train in fold 1. Keep original FID400 manifest order inside each fold.',
                loss='Within each fold compute standalone FID on its 200 baseline PNG features vs the fixed 2500 '
                     'training references. Differentiate only its own 200 features. Compute fresh native physical '
                     'VJPs and 32-D activation moments only for those training rows. Shrink the fold gradient in '
                     'its own moment eigenbasis, using the full procedure’s fixed original BF16 FF bias RMS.',
                selection='From each direction replay exactly the opposite fold for each nonzero signed BF16 fraction. '
                          'Zero and physical aliases reuse endpoints. Select the first minimum arithmetic mean of '
                          'the two validation FID200 scores. Pooled OOF FID400 mixes two weights and is descriptive.',
                refit='Apply the chosen fraction to the verified archived full-training FID direction. Require BF16 '
                      'byte equality with that archived candidate. Freeze the refit before reading development '
                      'features and running any new stage-20 development replay.',
                report='Report both fold validation curves, their mean, the pooled OOF curve, and the actual '
                       'full-training refit’s FID400 versus 2500 and matched references. Compare refit, full-training '
                       'step selection and original on matched FID160, including all paired differences. Both source '
                       'full-training results and the independent FID/KID comparison predate this study. FID160 '
                       'is a reused development cohort. No independent generation or new latency in this study.',
                budget=dict(new_full_trajectories=0,new_physical_vjps=400,nonzero_validation_replays_at_most=1600,
                            additional_development_replays_at_most=160,full_refit_replays=0))
    path = OUT/'design.json'
    if path.exists():
        if read(path)['design']!=plan:
            raise ValueError('Two-fold FID protocol changed')
    else:
        if any((OUT/name).exists() for name in ('fold0','fold1','fit_selection.json','comparison160.json')):
            raise ValueError('Register the split and selection before computing any fold scores')
        record(path,dict(registered_utc=datetime.now(timezone.utc).isoformat(),design=plan),immutable=True)
    return plan,train,dev,halves


def physical_candidates(original,grads,moments,rms):
    update,stats = direction(torch.stack(grads).double(),torch.stack(moments).double().mean(0),rms)
    weights = [(original.double()+f*update).bfloat16().contiguous() for f in FRACTIONS]
    if not torch.equal(weights[0],original) or not all(torch.isfinite(w).all() for w in weights):
        raise ValueError('Invalid physical refit steps')
    return weights,stats


def summed_inputs(item):
    g,m = item['gradient'],item['second_moment']
    if (g.dtype!=torch.float32 or g.shape!=(1152,32) or m.dtype!=torch.float32 or m.shape!=(32,32)
            or not torch.isfinite(g).all() or not g.norm()>0 or not torch.isfinite(m).all()
            or (m-m.T).norm()>1e-6*m.norm() or not m.trace()>0 or not item['audit']['capture_up_exact']):
        raise ValueError('Invalid physical native up VJP or activation moment')
    return g,m


def baseline(entries,ids):
    return np.stack([entries[i][2] for i in ids])


def checked_saved_features(folder,protocol,rows,indices,entries,weight,original):
    if torch.equal(weight,original):
        return baseline(entries,indices)
    wid = sha_tensor(weight)
    values = []
    for i in indices:
        path,signature,_ = entries[i]
        cache = folder/'features'/wid/path.name
        obj = checked_checkpoint(cache,dict(run=protocol,id=rows[i]['id'],capture_sha256=signature,weight=wid))
        value = obj['feature']
        if value.shape!=(2048,) or value.dtype!=torch.float32 or not torch.isfinite(value).all():
            raise ValueError(f'Invalid archived Clean-FID feature {cache}')
        values.append(value.numpy())
    return np.stack(values)


def matched_real(train,dev,plan):
    path = BANK/'anchor/real.npz'
    if digest(path)!=plan['matched_reference_sha256']:
        raise ValueError('Changed matched reference bank')
    names,features,_ = feature_data(path)
    positions = {v:i for i,v in enumerate(names.tolist())}
    x,y = [features[[positions[r['id']] for r in rows]] for rows in (train,dev)]
    design = read(PARENT/'design.json')['design']
    if (sha_tensor(torch.from_numpy(x))!=design['fit_real_features_sha256']
            or sha_tensor(torch.from_numpy(y))!=design['rerank_real_features_sha256']):
        raise ValueError('Changed training or development reference row order')
    return x,y


def preflight(plan,train,dev):
    from blackwell_quant.runtime import embedding_provenance
    from pixart_last_step_fit import CONFIG
    from run_experiments import state_fingerprint
    parent = read(PARENT/'design.json')['design']
    source = read(CONFIG)
    model = ROOT/'artifacts/models/pixart'
    artifact = STATE/(LAYER+'.pt')
    if (parent['native_state_fingerprint']!=state_fingerprint(STATE) or parent['source_sha256']!=digest(CONFIG)
            or source['encoder_provenance']!=embedding_provenance('pixart')
            or any(digest(model/file)!=h for file,h in parent['deployed_model_files'].items())
            or any(digest(ROOT/'src/blackwell_quant'/file)!=h for file,h in source['runtime_sha256'].items())
            or digest(artifact)!=parent['original_layer_sha256'] or read(REAL/'protocol.json')['manifest_sha256']!=digest(REAL/'manifest.json')):
        raise ValueError('Changed source weights, implementation or reference identities')
    original = load_tensors(artifact)['up'].bfloat16()
    # This RMS is independent of all image data, including the held-out fold.
    with safe_open(model/'transformer/diffusion_pytorch_model.safetensors',framework='pt',device='cpu') as state:
        rms = float(state.get_tensor(LAYER+'.bias').bfloat16().double().square().mean().sqrt())
    diag = read(PARENT/'gradient_diagnostics.json')
    if (sha_tensor(original)!=plan['original_up_sha256'] or diag['design_sha256']!=plan['prefix_protocol_sha256']
            or not np.isclose(rms,diag['statistics']['equivalent_output_rms'],rtol=1e-12,atol=0)):
        raise ValueError('Source activation shrinkage RMS differs from original BF16 bias RMS')
    refs = read(REAL/'manifest.json')
    if len(refs)!=2500 or {r['id'] for r in train+dev} & {r['id'] for r in refs}:
        raise ValueError('Unexpected shared generated and real training rows')
    target = real_bank(refs)
    train_real,dev_real = matched_real(train,dev,plan)
    indices = list(range(len(train)))
    entries = checked_prefixes(train,indices,plan['prefix_protocol_sha256'])
    full_run = plan['full_protocol_sha256']
    start = baseline(entries,indices)
    f0,cot = fid_cotangent(start,target)
    grads,moments,sigs = [],[],[]
    for i in indices:
        path,signature,_ = entries[i]
        p = FULL/'gradients'/path.name
        item = checked_checkpoint(p,dict(run=full_run,id=train[i]['id'],capture_sha256=signature,
                     original_up_sha256=plan['original_up_sha256'],cotangent_sha256=sha_tensor(torch.from_numpy(cot[i]))))
        g,m = summed_inputs(item)
        grads.append(g)
        moments.append(m)
        sigs.append(digest(p))
    weights,_ = physical_candidates(original,grads,moments,rms)
    fit = read(FULL/'fit_selection.json')
    archive = read(FULL/'direction.json')
    full_sel = read(FULL/'selection.json')
    checkpoint = FULL/'frozen_up.safetensors'
    ids = [sha_tensor(w) for w in weights]
    prior = fit['training']
    chosen = min(range(len(prior)),key=lambda j:prior[j]['fid'])
    frozen = load_file(str(checkpoint))
    if (fit['design_sha256']!=full_run or archive['design_sha256']!=full_run or archive['real_features_sha256']!=plan['reference_features_sha256']
            or fit['reference_features_sha256']!=plan['reference_features_sha256'] or ids!=archive['physical_candidate_sha256']
            or [v['weight'] for v in prior]!=ids or [v['fraction'] for v in prior]!=list(FRACTIONS) or abs(f0-prior[0]['fid'])>1e-7
            or fit['fit_winner_index']!=chosen or fit['fraction']!=FRACTIONS[chosen] or fit['checkpoint_sha256']!=digest(checkpoint)
            or not torch.equal(frozen['logical_up'],weights[chosen]) or not torch.equal(frozen['original_up'],original)
            or full_sel['fit_selection_sha256']!=plan['full_selection_sha256'] or any(full_sel[k]!=v for k,v in fit.items())):
        raise ValueError('Canonical full400 BF16 refit does not match the five archived physical steps or freeze')
    trials = []
    for j,weight in enumerate(weights):
        x = checked_saved_features(FULL,full_run,train,indices,entries,weight,original)
        f,m = fid_terms(x,target)['fid'],fid_terms(x,train_real)['fid']
        if abs(f-prior[j]['fid'])>1e-7 or abs(m-prior[j]['descriptive_matched_fid400'])>1e-7:
            raise ValueError('Original full400 physical candidate bank FIDs changed')
        trials.append(dict(fraction=FRACTIONS[j],logical_sha256=ids[j],packed_sha256=sha_tensor(pack_up(weight)),
                           features_sha256=sha_tensor(torch.from_numpy(x)),fid400_to_2500=f,matched_fid400=m))
    immutable = OUT/'preflight.json'
    sources = ['pixart_oof_fid_step.py','pixart_large_real_fit.py','pixart_shrunk_fid.py','pixart_fid_cotangent.py',
               'pixart_terminal_up.py','pixart_terminal_packed.py','pixart_scale_fit.py','pixart_up_fit.py']
    record(immutable,dict(design_sha256=digest(OUT/'design.json'),sources={f:digest(Path(__file__).with_name(f)) for f in sources},
           reference_sha256=plan['reference_features_sha256'],full400=trials,full_training_winner=chosen,
           full400_gradient_files_sha256=objhash(sigs),baseline_sha256=sha_tensor(torch.from_numpy(start)),
           fit_prefixes_sha256=objhash([entries[i][1] for i in indices]),original_bias_rms=rms,
           deployed_model_files=parent['deployed_model_files'],full_frozen_sha256=digest(checkpoint)),immutable=True)
    return original,rms,target,dev_real,entries,weights,trials,chosen


def fit_direction(pipe,gpu,cpu,train,indices,entries,target,original,rms,folder,run):
    # This objective and all of its VJPs see the fit rows only.
    x = baseline(entries,indices)
    value,cot = fid_cotangent(x,target)
    if abs(value-fid_terms(x,target)['fid'])>1e-7 or cot.shape!=x.shape:
        raise ValueError('Fold training value differs from differentiated FID')
    signature = objhash([train[i]['id'] for i in indices])
    grads,moments,receipts = [],[],[]
    original_id = sha_tensor(original)
    for j,i in enumerate(indices):
        path,cap,feature = entries[i]
        cache = folder/'gradients'/path.name
        keys = dict(run=run,fit_ids_sha256=signature,id=train[i]['id'],capture_sha256=cap,original_up_sha256=original_id,
                    cotangent_sha256=sha_tensor(torch.from_numpy(cot[j])))
        if not cache.exists():
            g,m,audit = up_vjp(pipe,load_tensors(path),original,gpu,cpu,cot[j],feature)
            save_tensors(cache,{**keys,'gradient':g,'second_moment':m,'audit':audit})
        g,m = summed_inputs(checked_checkpoint(cache,keys))
        grads.append(g)
        moments.append(m)
        receipts.append(digest(cache))
        if (j+1)%50==0:
            print(folder.name,'physical VJPs',j+1,'/',len(indices),flush=True)
    weights,stats = physical_candidates(original,grads,moments,rms)
    record(folder/'direction.json',dict(run=run,n=len(indices),fit_ids_sha256=signature,
           training_base_fid200_to_2500=value,training_base_sha256=sha_tensor(torch.from_numpy(x)),
           fold_cotangents_sha256=sha_tensor(torch.from_numpy(cot)),gradient_receipts_sha256=objhash(receipts),
           candidate_sha256=[sha_tensor(w) for w in weights],statistics=stats),immutable=True)
    return weights


def rendered_bank(pipe,gpu,original,weight,rows,indices,entries,folder,run):
    from PIL import Image
    from single_image_io import atomic_save_png

    if torch.equal(weight,original):
        return baseline(entries,indices)
    wid = sha_tensor(weight)
    vectors = []
    for i in indices:
        path,cap,_ = entries[i]
        cache = folder/'features'/wid/path.name
        png = cache.with_suffix('.png')
        keys = dict(run=run,id=rows[i]['id'],weight=wid,capture_sha256=cap)
        if not cache.exists():
            image,x = replay_up(pipe,load_tensors(path),weight,gpu)
            if image.mode!='RGB' or image.size!=(1024,1024):
                raise ValueError('Expected a full-resolution PixArt RGB image')
            png.parent.mkdir(parents=True,exist_ok=True)
            atomic_save_png(image,png)
            with Image.open(png) as saved:
                if saved.format!='PNG' or not np.array_equal(np.asarray(image),np.asarray(saved)):
                    raise ValueError('Stored native RGB endpoint differs from scored pixels')
            feat = torch.from_numpy(x).reshape(2048)
            save_tensors(cache,{**keys,'feature':feat,'png_sha256':digest(png),'feature_sha256':sha_tensor(feat)})
        item = checked_checkpoint(cache,keys)
        f = item['feature']
        if (f.dtype!=torch.float32 or f.shape!=(2048,) or not torch.isfinite(f).all()
                or sha_tensor(f)!=item['feature_sha256'] or digest(png)!=item['png_sha256']):
            raise ValueError('Changed OOF physical endpoint or feature')
        vectors.append(f.numpy())
    return np.stack(vectors)


def select_step(curves):
    values = np.array([[r['validation_fid200_to_2500'] for r in points] for points in curves])
    if (values.shape!=(2,len(FRACTIONS)) or not np.isfinite(values).all()
            or any([p['fraction'] for p in curve]!=list(FRACTIONS) for curve in curves)):
        raise ValueError('Expected two held-out curves on exactly five registered fractions')
    means = values.mean(0)
    return int(np.argmin(means)),means.tolist()


def validate_folds(pipe,gpu,train,halves,target,entries,original,weights,run):
    curves = []
    # Collect OOF predictions in the original manifest order. Every row must have exactly one held-out assignment.
    seen = np.zeros(len(train),int)
    pool = [np.empty((len(train),2048),np.float32) for _ in FRACTIONS]
    for j,fitted in enumerate(halves):
        folder = OUT/f'fold{j}'
        validation = halves[1-j]
        if len(fitted)!=SIZE or len(validation)!=SIZE or set(fitted)&set(validation):
            raise ValueError('A held-out suffix also supplied a gradient to its own weight')
        directional = read(folder/'direction.json')
        if (directional['run']!=run or directional['fit_ids_sha256']!=objhash([train[i]['id'] for i in fitted])
                or directional['candidate_sha256']!=[sha_tensor(w) for w in weights[j]]):
            raise ValueError('Validation direction differs from the frozen fold fit')
        seen[validation]+=1
        points = []
        for k,(fraction,weight) in enumerate(zip(FRACTIONS,weights[j],strict=True)):
            x = rendered_bank(pipe,gpu,original,weight,train,validation,entries,folder,run)
            f = fid_terms(x,target)['fid']
            points.append(dict(fraction=fraction,weight=sha_tensor(weight),features_sha256=sha_tensor(torch.from_numpy(x)),
                               validation_fid200_to_2500=f))
            pool[k][validation] = x
            print(folder.name,'opposite-fold FID',fraction,f,flush=True)
        record(folder/'validation.json',dict(run=run,direction_sha256=digest(folder/'direction.json'),
               heldout_ids_sha256=objhash([train[i]['id'] for i in validation]),n=len(validation),curve=points),immutable=True)
        curves.append(points)
    if not np.all(seen==1) or not np.array_equal(pool[0],baseline(entries,range(len(train)))):
        raise ValueError('Pooled OOF rows are missing, duplicated or out of order')
    winner,means = select_step(curves)
    return winner,means,curves,[fid_terms(x,target)['fid'] for x in pool]


def freeze(path,original,chosen,expected_id):
    if sha_tensor(chosen)!=expected_id:
        raise ValueError('The selected step differs from its registered physical full400 refit')
    if not path.exists():
        temp = path.with_suffix('.tmp')
        save_file({'original_up':original.clone(),'logical_up':chosen.clone()},str(temp))
        temp.replace(path)
    saved = load_file(str(path))
    if (set(saved)!={'original_up','logical_up'} or any(v.dtype!=torch.bfloat16 for v in saved.values())
            or not torch.equal(saved['original_up'],original) or not torch.equal(saved['logical_up'],chosen)):
        raise ValueError('Frozen OOF checkpoint changed')
    return digest(path)


def dev_bank(pipe,gpu,weight,original,prior,dev,indices,entries,full_run,run):
    if torch.equal(weight,original):
        return baseline(entries,indices),'original_capture'
    if torch.equal(weight,prior):
        return checked_saved_features(FULL,full_run,dev,indices,entries,prior,original),'full_training_winner_archive'
    return rendered_bank(pipe,gpu,original,weight,dev,indices,entries,OUT/'development',run),'new_frozen_replay'


def execute(plan,train,dev,halves,data):
    original,rms,target,dev_real,entries,full_weights,trials,prior_index = data
    exclusive()
    if '5090' not in torch.cuda.get_device_name() or torch.cuda.get_device_capability()!=(12,0):
        raise ValueError('Expected native RTX 5090 SM120')
    pipe = load_pipeline('pixart')
    replace_layers(pipe.transformer,STATE,'native')
    pipe.transformer.eval().requires_grad_(False)
    pipe.vae.eval().requires_grad_(False)
    pipe.vae.enable_gradient_checkpointing()
    if not torch.equal(canonical_up(pipe),original):
        raise ValueError('Installed native up differs from registered BF16 bytes')
    gpu,cpu = ImageEvaluator(device='cuda',batch_size=1),ImageEvaluator(device='cpu',batch_size=1)
    cpu._inception().eval().requires_grad_(False)
    run = digest(OUT/'preflight.json')
    weights = [fit_direction(pipe,gpu,cpu,train,h,entries,target,original,rms,OUT/f'fold{j}',run) for j,h in enumerate(halves)]
    best,means,curves,pooled = validate_folds(pipe,gpu,train,halves,target,entries,original,weights,run)
    chosen = full_weights[best]
    ckpt = OUT/'frozen_up.safetensors'
    frozen_sha = freeze(ckpt,original,chosen,trials[best]['logical_sha256'])
    lock = OUT/'fit_selection.json'
    record(lock,dict(design_sha256=digest(OUT/'design.json'),preflight_sha256=run,fit_winner_index=best,
           fraction=FRACTIONS[best],checkpoint_sha256=frozen_sha,logical_up_sha256=sha_tensor(chosen),
           packed_up_sha256=sha_tensor(pack_up(chosen)),fold_validation_curves=curves,mean_heldout_fid200_to_2500=means,
           descriptive_pooled_oof_fid400_to_2500=pooled,fold_receipts=[digest(OUT/f'fold{j}'/'validation.json') for j in (0,1)],
           refit_full400=trials[best],full_training_winner=trials[prior_index],original=trials[0]),immutable=True)
    # Neither a new development feature nor an archived candidate feature is consulted in selecting the step.
    indices = list(range(len(dev)))
    rank = checked_prefixes(dev,indices,plan['prefix_protocol_sha256'])
    banks,sources = {},{}
    ids = dict(oof=best,full_training=prior_index,original=0)
    for name,index in ids.items():
        banks[name],sources[name] = dev_bank(pipe,gpu,full_weights[index],original,full_weights[prior_index],dev,
                                             indices,rank,plan['full_protocol_sha256'],run)
    scores = {k:fid_terms(x,dev_real)['fid'] for k,x in banks.items()}
    prior = read(FULL/'selection.json')
    if (abs(prior['rerank_baseline_fid']-scores['original'])>1e-7 or abs(prior['rerank_fid']-scores['full_training'])>1e-7
            or digest(FULL/'selection.json')!=plan['full_development_sha256']):
        raise ValueError('Physical development banks do not reproduce the known baseline and full-training winner')
    deltas = {}
    for a,b in [('oof','original'),('oof','full_training'),('full_training','original')]:
        aux = paired_sensitivity(banks[a],banks[b],dev_real,8,20261207)
        delta = scores[a]-scores[b]
        if abs(aux['full']['difference']-delta)>1e-7:
            raise ValueError('Independent paired FID difference disagrees')
        d = {metric:trials[ids[a]][metric]-trials[ids[b]][metric] for metric in ('fid400_to_2500','matched_fid400')}
        deltas[a+'_minus_'+b] = dict(**d,matched_fid160=delta,matched_fid160_approximate_t95=aux['approximate_t95'])
    record(OUT/'comparison160.json',dict(status='measured',n=160,fit_selection_sha256=digest(lock),freeze_sha256=frozen_sha,
           source_full_training_sha256=plan['full_development_sha256'],roles={k:trials[j] for k,j in ids.items()},
           matched_fid160=scores,contrasts=deltas,development_source=sources,development_manifest_sha256=plan['development_sha256'],
           validation_reference_sha256=sha_tensor(torch.from_numpy(dev_real)),development_feature_sha256={k:sha_tensor(torch.from_numpy(x)) for k,x in banks.items()},
           n_new_dev_replays=160 if sources['oof']=='new_frozen_replay' else 0,scope='Development results for the single full400 refit. '
           'OOF selection scores evaluate a fitting procedure and do not represent a single deployed weight.'),immutable=True)
    print('OOF REFIT STEP',FRACTIONS[best],scores,deltas,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepare',action='store_true',help='Register folds and reconstruct all five original FID400 fit weights on CPU')
    args = p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan,train,dev,halves = register()
        data = preflight(plan,train,dev)
        if args.prepare:
            print('Verified original BF16 bias RMS and all five archived full400 physical steps',OUT/'preflight.json')
        else:
            execute(plan,train,dev,halves,data)
