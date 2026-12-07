"""Optimize row-tied physical E4M3 scale moves on measured PixArt FID400, then compare on FID160."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
from pathlib import Path

import numpy as np
from PIL import Image
from safetensors.torch import load_file, save_file
from scipy.stats import t
import torch

from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import ImageEvaluator
from blackwell_quant.runtime import ROOT, load_pipeline, replace_layers
from cubic_kid import CubicKID
from pixart_bias_search import score_precision
from pixart_fid_cotangent import fid_cotangent
from pixart_fullpanel_fit import OUT as PREFIX, prepare as prepare_prefixes
from pixart_last_step_fit import LAYER, STATE, read, sha_tensor
from pixart_last_step_paired2000 import objhash
from pixart_scale_fit import BUDGETS, OUT as SMALL, checked_prefixes
from pixart_scale_fullpanel import OUT as RAW
from pixart_terminal_gradient import checked_checkpoint, digest, load_tensors, record, save_tensors
from pixart_terminal_packed import check_scoring_repeat
from pixart_terminal_scale import FP8, canonical_scales, pack_scales, replay_scales, step_scales, unpack_scales
from pixart_tied_scale_transfer import proposals
from search_fid_features import fid_terms
from single_image_io import atomic_save_png


OUT = RAW.parent/'tied_scale_fid400_v1'
PAIRS = [('tied','raw'),('tied','svd32'),('raw','svd32')]


def delete_groups(rows):
    # draw interleaves ten categories; two full rounds per deletion group.
    labels = np.arange(len(rows))//20
    categories = np.array([r['category'] for r in rows])
    if len(rows)!=160 or any(sorted(Counter(categories[labels==g]).values())!=[2]*10 for g in range(8)):
        raise ValueError('Expected eight category-balanced 20-row delete groups')
    return labels


def register():
    info = read(RAW/'design.json')['design']
    obs = SMALL/'tied_scale_transfer.json'
    study = read(obs)
    scripts = Path(__file__).parent
    train = read(PREFIX/'fit_manifest.json')
    dev = read(PREFIX/'rerank_manifest.json')
    if (study['source_sha256']!=digest(scripts/'pixart_tied_scale_transfer.py')
            or study['fit_sha256']!=digest(SMALL/'fit_selection.json')
            or study['manifest_sha256']!=digest(SMALL/'fit_manifest.json')
            or len(train)!=400 or len({r['id'] for r in train+dev})!=560
            or info['parent_sha256']!=digest(PREFIX/'design.json')
            or info['fit_manifest_sha256']!=digest(PREFIX/'fit_manifest.json')
            or info['rerank_manifest_sha256']!=digest(PREFIX/'rerank_manifest.json')
            or info['budgets']!=list(BUDGETS)
            or any(digest(scripts/name)!=h for name,h in info['implementation'].items())):
        raise ValueError('Mismatched registered scale or transfer study')
    spec = dict(raw_protocol_sha256=digest(RAW/'design.json'), prefix_protocol_sha256=info['parent_sha256'],
        source_observation_sha256=digest(obs), proposal_source_sha256=study['source_sha256'],
        training_sha256=info['fit_manifest_sha256'],development_sha256=info['rerank_manifest_sha256'],
        training_real_sha256=info['fit_real_sha256'],development_real_sha256=info['rerank_real_sha256'],
        original_scale_sha256=info['original_scale_sha256'],settings=info['settings'],budgets=list(BUDGETS),
        gradient='Sum the same 400 physical PNG-to-FID scale VJPs used by the raw FID400 optimizer, without additional backward passes.',
        update="At zero use original. At .01,.10,1 use proposals(g,lower,upper,fraction)['per_output']. Each selected output "
               "shares one feasible E4M3 neighbor direction. Retain zero and boundary rules of step_scales. Audit all bytes.",
        budget='Both optimizers evaluate four fractions including zero on the identical 400 prefixes. Tied fractions budget '
               'output rows and raw fractions budget individual scale bytes. Report actual changed rows and bytes per arm.',
        fit='First minimum actual native matched-reference FID400 locks a physical checkpoint before development. Raw is independently '
            'frozen by its own registered FID400 minimum. SVD32 is the shared original. Do not use KID for weight selection.',
        development='Same 160 development prefixes; report full, unscaled polynomial KID and clean FID for all three arms. '
                    'Primary exploratory contrast tied minus raw FID160. Also report tied minus SVD32 and raw minus SVD32 '
                    'for each metric. Negative differences favor the first arm. Shared prior method-development panel.',
        group_sha256=objhash(delete_groups(dev).tolist()),
        interval='Eight fixed category-balanced groups of 20 in manifest order. Delete the same prompt indices in both '
                 'arms and real bank. Approximate t(7) sensitivity intervals conditional on fixed prompts and diffusion seeds.',
        resource_budget=dict(extra_full_trajectories=0,extra_physical_vjps=0,max_tied_fit_suffix_replays=1200,
                             max_development_suffix_replays=320),
        materialization='Score lossless 1024x1024 native RGB endpoint PNGs with the registered clean feature extractor. '
                        'Ordinary latency and independent FID are outside this development comparison.')
    path = OUT/'design.json'
    if path.exists():
        if read(path)['design']!=spec:
            raise ValueError('Tied-scale preregistration changed')
    else:
        if any((RAW/n).exists() for n in ('gradients','features','fit_selection.json','selection.json')) or (OUT/'features').exists():
            raise ValueError('Register row-tied scales before generating the raw 400-wide comparator')
        record(path,dict(registered_utc=datetime.now(timezone.utc).isoformat(),design=spec),immutable=True)
    return spec


def bind():
    scripts = Path(__file__).parent
    sources = [Path(__file__), *(scripts/name for name in ('pixart_tied_scale_transfer.py','pixart_scale_fit.py',
               'pixart_terminal_scale.py','pixart_terminal_packed.py','pixart_fid_cotangent.py','cubic_kid.py',
               'pixart_fullpanel_fit.py','pixart_last_step_fit.py','pixart_bias_search.py')),
               ROOT/'scripts/search_fid_features.py',ROOT/'scripts/single_image_io.py',ROOT/'src/blackwell_quant/evaluation.py']
    identity = dict(protocol_sha256=digest(OUT/'design.json'),sources={str(p.relative_to(ROOT)):digest(p) for p in sources})
    path = OUT/'implementation.json'
    if not path.exists() and ((RAW/'fit_selection.json').exists() or (OUT/'features').exists()):
        raise ValueError('Bind implementation before raw results or tied replays')
    record(path,identity,immutable=True)
    return digest(path)


def tied_weight(original, gradient, budget):
    if (original.device.type!='cpu' or original.dtype!=FP8 or original.ndim!=2 or not original.numel()
            or gradient.shape!=original.shape or not torch.isfinite(gradient).all()
            or gradient.device.type!='cpu' or not 0<=budget<=1):
        raise ValueError('Invalid tied microscale proposal')
    raw = original.contiguous().view(torch.uint8)
    if (raw>126).any():
        raise ValueError('Nonphysical unsigned scale')
    if budget==0:
        return original.clone()
    ones = torch.ones(original.shape)
    old = original.float()
    lower,upper = [(step_scales(original,s*ones,1.).float()-old).numpy() for s in (1.,-1.)]
    move = proposals(gradient.double().numpy(),lower,upper,budget)['per_output']
    value = old.double()+torch.from_numpy(move)
    new = value.to(FP8)
    byte = new.view(torch.uint8)
    diff = byte.to(torch.int16)-raw.to(torch.int16)
    if (not torch.equal(value,new.double()) or (byte>126).any() or (diff.abs()>1).any()
            or ((byte==0)!=(raw==0)).any() or ((diff.amin(1)<0)&(diff.amax(1)>0)).any()
            or (diff.any(1).sum()>max(1,int(len(original)*budget)))):
        raise ValueError('Tied E4M3 conversion lost a byte, direction or budget')
    return new


def weight_stats(weight, original, grad):
    raw, orig = weight.contiguous().view(torch.uint8), original.contiguous().view(torch.uint8)
    changed = raw!=orig
    packed = pack_scales(weight)
    if not torch.equal(unpack_scales(packed).view(torch.uint8),raw):
        raise ValueError('Physical packed scale bytes differ from logical proposal')
    delta = weight.double()-original.double()
    return dict(weight=sha_tensor(weight),packed_sha256=sha_tensor(packed),changed_rows=int(changed.any(1).sum()),
                changed_bytes=int(changed.sum()),bytes_up=int((raw>orig).sum()),bytes_down=int((raw<orig).sum()),
                squared_scale_move=float(delta.square().sum()),linear_prediction=float((grad*delta).sum()))


def checked_samples(rows, indices, parent_sha):
    entries = checked_prefixes(rows,indices,parent_sha)
    receipts = []
    for i in indices:
        path,signature,feature = entries[i]
        capture = torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        png = path.with_suffix('.png')
        if (capture['png_sha256']!=digest(png) or capture['run']!=parent_sha or capture['id']!=rows[i]['id']
                or feature.size!=2048):
            raise ValueError(f'Invalid archived PNG or native capture for {rows[i]["id"]}')
        with Image.open(png) as image:
            if image.format!='PNG' or image.mode!='RGB' or image.size!=(1024,1024):
                raise ValueError(f'Invalid baseline PNG at {png}')
            image.verify()
        receipts.append(dict(id=rows[i]['id'],capture=signature,png=capture['png_sha256'],
                             baseline=digest(path.with_suffix('.baseline.pt'))))
    return entries,objhash(receipts)


def base(entries,indices):
    return np.stack([entries[i][2] for i in indices])


def raw_bank(rows,indices,entries,weight_id,original_id,raw_sha):
    if weight_id==original_id:
        return base(entries,indices)
    result = []
    for i in indices:
        path,signature,_ = entries[i]
        archive = RAW/'features'/weight_id/path.name
        item = checked_checkpoint(archive,dict(run=raw_sha,id=rows[i]['id'],weight=weight_id,capture_sha256=signature))
        feat = item['feature']
        if feat.dtype!=torch.float32 or feat.shape!=(2048,) or not feat.isfinite().all():
            raise ValueError(f'Invalid native reference feature at {archive}')
        result.append(feat.numpy())
    return np.stack(result)


def sum_gradient(rows,train,entries,real,original_id,run):
    x = base(entries,train)
    f,cot = fid_cotangent(x,real[train])
    if abs(f-fid_terms(x,real[train])['fid'])>1e-7:
        raise ValueError('Reconstructed raw FID gradient objective differs')
    grad = torch.zeros((1152,288),dtype=torch.float64)
    digests = []
    for i,v in zip(train,cot,strict=True):
        path,signature,_ = entries[i]
        loc = RAW/'gradients'/path.name
        item = checked_checkpoint(loc,dict(run=run,id=rows[i]['id'],original_scale_sha256=original_id,
                                  capture_sha256=signature,cotangent_sha256=sha_tensor(torch.from_numpy(v))))
        g = item['gradient']
        if (g.dtype!=torch.float32 or g.shape!=grad.shape or not g.isfinite().all() or not g.norm()>0
                or not item['audit']['capture_scales_exact']):
            raise ValueError(f'Invalid raw physical FID gradient at {loc}')
        grad += g
        digests.append(digest(loc))
    return grad,objhash(digests)


def frozen_raw(rows,train,entries,real,original,gradient,run):
    path = RAW/'fit_selection.json'
    fit = read(path)
    ckpt = RAW/'frozen_scales.safetensors'
    w = load_file(str(ckpt))
    original_id = sha_tensor(original)
    saved = fit['training']
    if (fit['design_sha256']!=run or digest(ckpt)!=fit['checkpoint_sha256'] or fit['fit_count']!=len(train)
            or set(w)!={'logical_scales','original_scales'} or sha_tensor(w['original_scales'])!=original_id
            or [p['fraction'] for p in saved]!=list(BUDGETS)):
        raise ValueError('Invalid raw scale freeze')
    trials = []
    for fraction,prior in zip(BUDGETS,saved,strict=True):
        weight = step_scales(original,gradient,fraction)
        stats = weight_stats(weight,original,gradient)
        bank = raw_bank(rows,train,entries,stats['weight'],original_id,run)
        f = fid_terms(bank,real[train])['fid']
        if (abs(f-prior['fid'])>1e-7 or stats['weight']!=prior['weight'] or stats['changed_bytes']!=prior['changed_groups']
                or abs(stats['linear_prediction']-prior['linear_prediction'])>1e-7):
            raise ValueError('Stored raw FID400 or physical steps do not reproduce')
        trials.append(dict(fraction=fraction,**stats,fid=f,features_sha256=sha_tensor(torch.from_numpy(bank))))
    best = min(range(len(trials)),key=lambda j:trials[j]['fid'])
    if (best!=fit['fit_winner_index'] or fit['fraction']!=BUDGETS[best] or w['logical_scales'].dtype!=FP8
            or w['logical_scales'].shape!=original.shape or sha_tensor(w['logical_scales'])!=trials[best]['weight']):
        raise ValueError('Raw fitted scale byte identity changed')
    return w['logical_scales'],dict(training=trials,winner=best,fit_sha256=digest(path),checkpoint_sha256=digest(ckpt))


def native_bank(pipe,ev,rows,indices,entries,weight,original,run):
    wid = sha_tensor(weight)
    if wid==sha_tensor(original):
        return base(entries,indices)
    result = []
    for j,i in enumerate(indices):
        path,signature,_ = entries[i]
        cached = OUT/'features'/wid/path.name
        png = cached.with_suffix('.png')
        expected = dict(run=run,id=rows[i]['id'],weight=wid,capture_sha256=signature)
        if not cached.exists():
            image,replayed = replay_scales(pipe,load_tensors(path),weight,ev)
            if image.size!=(1024,1024) or image.mode!='RGB':
                raise ValueError('Unexpected native rendered size or channels')
            png.parent.mkdir(parents=True,exist_ok=True)
            atomic_save_png(image,png)
            with Image.open(png) as persisted:
                if persisted.format!='PNG' or not np.array_equal(np.asarray(image),np.asarray(persisted)):
                    raise ValueError('Saved endpoint PNG differs from replay')
            with score_precision():
                f = ev.fid_features([png])[0]
            audit = check_scoring_repeat(replayed,f)
            save_tensors(cached,{**expected,'feature':torch.from_numpy(f).reshape(2048),'png_sha256':digest(png),
                                 'feature_sha256':sha_tensor(torch.from_numpy(f)),'png_scorer_audit':audit})
        item = checked_checkpoint(cached,expected)
        f = item['feature']
        if (f.shape!=(2048,) or f.dtype!=torch.float32 or not f.isfinite().all() or sha_tensor(f)!=item['feature_sha256']
                or digest(png)!=item['png_sha256'] or item['png_scorer_audit']['scorer_repeat_max_abs']>5e-5
                or item['png_scorer_audit']['scorer_repeat_relative_l2']>1e-5):
            raise ValueError(f'Invalid physical image or feature in {cached}')
        result.append(f.numpy())
        if (j+1)%100==0:
            print('Scale replay',wid[:8],j+1,'/',len(indices),flush=True)
    return np.stack(result)


def compare(matrices,reference,labels):
    if set(matrices)!={'tied','raw','svd32'} or len(reference)!=len(labels):
        raise ValueError('Expected aligned tied, raw and SVD32 endpoints')
    if any(v.shape!=reference.shape for v in matrices.values()) or set(np.unique(labels))!=set(range(8)):
        raise ValueError('Wrong feature panel or delete groups')
    scores,deleted = {},{}
    for i in [-1,*range(8)]:
        keep = labels!=i
        real = reference[keep]
        kid = CubicKID(real)
        evaluated = {name:dict(fid=fid_terms(values[keep],real)['fid'],kid=kid.score(values[keep]))
                     for name,values in matrices.items()}
        if i<0:
            scores = evaluated
        else:
            deleted[i] = evaluated
    pairs = {}
    for a,b in PAIRS:
        pair = {}
        for term in ('fid','kid'):
            delta = scores[a][term]-scores[b][term]
            v = np.asarray([d[a][term]-d[b][term] for d in deleted.values()])
            se = float(np.sqrt(7/8*np.square(v-v.mean()).sum()))
            width = float(t.ppf(.975,7)*se)
            pair[term] = dict(delta=delta,delete_group_deltas=v.tolist(),se=se,approximate_t95=[delta-width,delta+width])
        pairs[a+'_minus_'+b] = pair
    return scores,pairs


def execute(spec,run):
    if not (RAW/'selection.json').is_file():
        raise FileNotFoundError('Complete the registered 400-row raw microscale fit before starting comparison')
    exclusive()
    if '5090' not in torch.cuda.get_device_name() or torch.cuda.get_device_capability()!=(12,0):
        raise ValueError('Expected RTX 5090 SM120 for physical replays')
    torch.set_num_threads(4)
    rows,train,rank,real = prepare_prefixes()
    if (sha_tensor(torch.from_numpy(real[train]))!=spec['training_real_sha256']
            or sha_tensor(torch.from_numpy(real[rank]))!=spec['development_real_sha256']
            or read(RAW/'fit_manifest.json')!=[rows[i] for i in train]):
        raise ValueError('Changed image manifest or matched real bank')
    entries,fit_prefixes = checked_samples(rows,train,spec['prefix_protocol_sha256'])
    pipe = load_pipeline('pixart')
    replace_layers(pipe.transformer,STATE,'native')
    pipe.transformer.eval().requires_grad_(False)
    pipe.vae.eval().requires_grad_(False)
    ev = ImageEvaluator(device='cuda',batch_size=1)
    original = canonical_scales(pipe)
    if sha_tensor(original)!=spec['original_scale_sha256']:
        raise ValueError('Installed native scale bytes differ from original')
    raw_sha = spec['raw_protocol_sha256']
    grad,gradients_sha = sum_gradient(rows,train,entries,real,spec['original_scale_sha256'],raw_sha)
    raw,raw_info = frozen_raw(rows,train,entries,real,original,grad,raw_sha)
    weights,trials = [],[]
    for fraction in BUDGETS:
        weight = tied_weight(original,grad,fraction)
        bank = native_bank(pipe,ev,rows,train,entries,weight,original,run)
        trial = dict(fraction=fraction,**weight_stats(weight,original,grad),
                     fid=fid_terms(bank,real[train])['fid'],kid=CubicKID(real[train]).score(bank),
                     features_sha256=sha_tensor(torch.from_numpy(bank)))
        print('TIED SCALE FID400',trial,flush=True)
        weights.append(weight)
        trials.append(trial)
    best = min(range(len(trials)),key=lambda j:trials[j]['fid'])
    chosen = weights[best]
    checkpoint = OUT/'frozen_scales.safetensors'
    if not checkpoint.exists():
        temp = checkpoint.with_suffix('.tmp')
        save_file(dict(logical_scales=chosen.contiguous(),original_scales=original.contiguous()),str(temp))
        temp.replace(checkpoint)
    saved = load_file(str(checkpoint))
    if (set(saved)!={'original_scales','logical_scales'} or sha_tensor(saved['original_scales'])!=sha_tensor(original)
            or sha_tensor(saved['logical_scales'])!=trials[best]['weight'] or saved['logical_scales'].dtype!=FP8
            or saved['logical_scales'].shape!=original.shape):
        raise ValueError('Tied 400-row fit no longer matches frozen original or candidate')
    sel = OUT/'fit_selection.json'
    record(sel,dict(design_sha256=digest(OUT/'design.json'),implementation_sha256=run,fit_count=len(train),
                    frozen_sha256=digest(checkpoint),training=trials,fit_winner_index=best,fraction=BUDGETS[best],
                    raw=raw_info,gradient_files_sha256=gradients_sha,fit_prefix_receipts_sha256=fit_prefixes),immutable=True)
    # The development suffixes enter only after both training minima have been frozen.
    dev,dev_prefixes = checked_samples(rows,rank,spec['prefix_protocol_sha256'])
    dev_rows = [rows[i] for i in rank]
    labels = delete_groups(dev_rows)
    if objhash(labels.tolist())!=spec['group_sha256']:
        raise ValueError('Changed development deletion groups')
    arms = dict(tied=chosen,raw=raw,svd32=original)
    banks = {name:native_bank(pipe,ev,rows,rank,dev,w,original,run) for name,w in arms.items()}
    archived = raw_bank(rows,rank,dev,sha_tensor(raw),sha_tensor(original),raw_sha)
    audit = [check_scoring_repeat(x,y) for x,y in zip(banks['raw'],archived,strict=True)]
    prior = read(RAW/'selection.json')
    f = fid_terms(archived,real[rank])['fid']
    f0 = fid_terms(banks['svd32'],real[rank])['fid']
    raw_lock = read(RAW/'fit_selection.json')
    if (prior['fit_selection_sha256']!=raw_info['fit_sha256'] or any(prior[k]!=v for k,v in raw_lock.items())
            or prior['rerank_count']!=len(rank) or abs(f-prior['rerank_fid'])>1e-7
            or abs(f0-prior['rerank_baseline_fid'])>1e-7 or abs(prior['rerank_delta']-(f-f0))>1e-7):
        raise ValueError('Archived raw development scores differ from its original feature bank')
    scores,pairs = compare(banks,real[rank],labels)
    record(OUT/'comparison160.json',dict(status='measured',n=len(rank),selection_sha256=digest(sel),
           implementation_sha256=run,raw_selection_sha256=digest(RAW/'selection.json'),raw_archive_fid160=f,
           raw_replay_max_abs=max(d['scorer_repeat_max_abs'] for d in audit),
           raw_replay_max_relative=max(d['scorer_repeat_relative_l2'] for d in audit),
           manifest_sha256=spec['development_sha256'],reference_features_sha256=spec['development_real_sha256'],
           development_prefix_receipts_sha256=dev_prefixes,group_sha256=spec['group_sha256'],
           weights={k:sha_tensor(v) for k,v in arms.items()},features_sha256={k:sha_tensor(torch.from_numpy(v)) for k,v in banks.items()},
           scores=scores,contrasts=pairs,primary='tied_minus_raw/fid',
           scope='Shared-prefix development FID160 and unscaled KID160. Compare within the same 160 prompts and native layer.'),
           immutable=True)
    print('TIED VS RAW AND SVD32 FID160',scores,pairs['tied_minus_raw'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true',help='Register and bind code using CPU')
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spec = register()
        run = bind()
        if not args.prepare:
            execute(spec,run)
