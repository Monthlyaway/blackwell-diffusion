"""Complete the PixArt FID/KID FID400 deployment panel with BF16 and text-K/V-protected controls."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
from pathlib import Path
from statistics import median
import time

import numpy as np
from scipy.stats import t
import torch

from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import ImageEvaluator
from blackwell_quant.research.scope_control import install_scope, protected_text_kv
from blackwell_quant.runtime import ROOT, encoder_cache_key, generate_one, load_pipeline, replace_layers, target_layers
from confirm_pixart_terminal import policy, verified_bank
from pixart_bias_search import score_precision
import pixart_fid_kid_confirm400 as parent
from pixart_fid_kid_panel400 import orders
from pixart_last_step_fit import CONFIG, STATE, read, sha_tensor
from pixart_last_step_paired2000 import groups, objhash
from pixart_terminal_gradient import digest, record
from pixart_terminal_up import canonical_up
from pixart_up_confirm import InstalledUp
from run_experiments import state_fingerprint
from search_fid_features import cache_features, fid_terms
from single_image_io import atomic_save_png


PARENT = parent.OUT
OUT = PARENT.parent/'fid_kid_scope_baselines400_v1'
NEW = ('bf16','svd32_kv_bf16')
PANEL = 'pixart_scope_baselines400'


def register():
    rows = read(PARENT/'manifest.json')
    spec = read(PARENT/'protocol.json')['design']
    selection = read(PARENT/'selection.json')
    execution = read(PARENT/'execution.json')
    if (digest(PARENT/'manifest.json')!=spec['manifest_sha256'] or len(rows)!=spec['n'] or len(rows)!=400
            or sorted(Counter(r['category'] for r in rows).values())!=[40]*10
            or objhash(groups(rows).tolist())!=spec['delete_labels_sha256']
            or objhash([r['id'] for r in rows])!=spec['ordered_ids_sha256'] or spec['scoring']!=policy()
            or execution['selection_sha256']!=digest(PARENT/'selection.json') or execution['weights']!=selection['weights']
            or selection['protocol_sha256']!=digest(PARENT/'protocol.json') or execution['source']!=digest(CONFIG)
            or execution['state']!=state_fingerprint(STATE)):
        raise ValueError('Changed parent head-to-head registration or deployment')
    arms = list(selection['weights'])+list(NEW)
    roles = dict(selection['role_to_arm'],**{k:k for k in NEW})
    fixed = dict(parent_protocol_sha256=digest(PARENT/'protocol.json'),parent_run=digest(PARENT/'execution.json'),
        parent_selection_sha256=digest(PARENT/'selection.json'),parent_implementation_sha256=digest(PARENT/'implementation.json'),
        manifest_sha256=spec['manifest_sha256'],ordered_ids_sha256=spec['ordered_ids_sha256'],
        delete_labels_sha256=spec['delete_labels_sha256'],model='PixArt-Sigma',n=400,resolution=1024,steps=20,
        cfg=4.5,batch=1,scorer=spec['scoring'],numeric=execution['numeric'],source_config_sha256=digest(CONFIG),
        state_fingerprint=execution['state'],scope_installer_sha256=digest(ROOT/'src/blackwell_quant/research/scope_control.py'),
        scope=dict(bf16='Original BF16 PixArt transformer; 0/280 native target projections.',
                   svd32_kv_bf16='Custom SVD32 with original BF16 cross-attention text K/V in all 28 blocks. '
                   '224/280 target projections use native NVFP4. The other three role weights quantize all 280. '
                   'Only the K/V protection matches the paper scope; this is a custom SVD32 checkpoint.'),
        weights=selection['weights'],role_to_arm=roles,physical_arms=arms,new=list(NEW),
        quality='Generate ordinary deployments for the two added controls only. Score their full PNGs against the '
                'exact parent reference and reuse all frozen, ordinary parent generated feature banks and FIDs. '
                'Quality runs for the two controls are balanced within category, and run separately from the parent.',
        comparison='Report all pairwise ordinary FID400 differences including ties; primary supplementary contrasts '
                   'are each frozen fit minus BF16 and minus custom SVD32 with text K/V BF16. Evaluation only.',
        uncertainty='Ten paired delete groups fixed by the parent, four prompts per category per group. '
                    'Drop candidate, control and real rows together; intervals use t(9).',
        timing='Interleave all unique ordinary deployments together on parent prompts [:13], three warmups then ten '
               'timed calls per arm. Independently balance warmup and timed arm order. Timing includes cached embedding '
               'loads and transfers, denoising, VAE and PIL. Speedup equals control median divided by candidate median.',
        generation_order_sha256=objhash(orders(rows,list(NEW),'scope_baselines/generate')),
        timing_order_sha256=objhash(timing_order(rows,arms)))
    path = OUT/'protocol.json'
    if path.exists():
        if read(path)['design']!=fixed:
            raise ValueError('Supplementary PixArt control design changed')
    else:
        if any((PARENT/name).exists() for name in ('fid.json','completion.json','features')) or (OUT/'rows').exists():
            raise ValueError('Register before scoring the parent or supplementary controls')
        record(path,dict(registered_utc=datetime.now(timezone.utc).isoformat(),design=fixed),immutable=True)
    return fixed,rows


def timing_order(rows,arms):
    schedule = {}
    for name,batch in [('warmup',rows[:3]),('timed',rows[3:13])]:
        schedule.update(orders([dict(r,category='timing') for r in batch],arms,'scope_baselines/timing/'+name))
    return schedule


def bind():
    sources = [Path(__file__),Path(parent.__file__),Path(__file__).with_name('pixart_up_confirm.py'),
               Path(__file__).with_name('pixart_fid_kid_panel400.py'),Path(__file__).with_name('confirm_pixart_terminal.py'),
               ROOT/'src/blackwell_quant/runtime.py',ROOT/'src/blackwell_quant/native.py',
               ROOT/'src/blackwell_quant/research/scope_control.py',ROOT/'scripts/search_fid_features.py']
    path = OUT/'implementation.json'
    if not path.exists() and ((PARENT/'fid.json').exists() or (OUT/'rows').exists()):
        raise ValueError('Lock the implementation before parent FID is measured')
    model_files = read(parent.PARENT/'design.json')['design']['deployed_model_files']
    if any(digest(ROOT/'artifacts/models/pixart'/name)!=sig for name,sig in model_files.items()):
        raise ValueError('Changed PixArt transformer, VAE or scheduler')
    record(path,dict(protocol_sha256=digest(OUT/'protocol.json'),source={str(p.relative_to(ROOT)):digest(p) for p in sources},
                     model_files=model_files,native_layer_metadata_sha256=digest(CONFIG.with_name('layer_metadata.json'))),immutable=True)
    return digest(path)


def parent_banks(plan,rows):
    completion = read(PARENT/'completion.json')
    fp = PARENT/'fid.json'
    score = read(fp)
    execution = read(PARENT/'execution.json')
    if (completion['status']!='measured' or completion['n']!=400 or completion['fid_sha256']!=digest(fp)
            or completion['run']!=plan['parent_run'] or score['run']!=plan['parent_run']
            or completion['selection_sha256']!=plan['parent_selection_sha256'] or score['role_to_arm']!=
               {r:a for r,a in plan['role_to_arm'].items() if r not in NEW}):
        raise ValueError('Parent ordinary reference and feature banks are incomplete')
    hashes = [digest(PARENT/'rows'/(r['filename']+'.json')) for r in rows]
    receipt = objhash(hashes)
    if receipt!=score['ordered_receipts_sha256']:
        raise ValueError('Changed parent generation receipts')
    banks,sources = {},{}
    for arm in ['reference',*plan['weights']]:
        key = arm if arm=='reference' else 'ordinary/'+arm
        paths = ([Path(r['reference_image']) for r in rows] if arm=='reference' else
                 [parent.img_path('ordinary',arm,r) for r in rows])
        file = PARENT/'features'/(key+'.npz')
        expected = dict(plan['scorer'],run=plan['parent_run'],source=key,ordered_receipts_sha256=receipt)
        mat = verified_bank(file,rows,paths,expected)
        sig = digest(file)
        if sig!=score['feature_sha256'][key]:
            raise ValueError(f'Parent physical feature cache changed: {arm}')
        if arm=='reference':
            if objhash([digest(p) for p in paths])!=execution['ordered_reference_sha256']:
                raise ValueError('Changed matched reference images')
        elif abs(fid_terms(mat,banks['reference'])['fid']-score['physical_fid'][key]['fid'])>1e-7:
            raise ValueError('Stored parent ordinary FID differs from validated features')
        banks[arm] = mat
        sources[arm] = dict(path=str(file.relative_to(ROOT)),sha256=sig,quality_file=str(fp.relative_to(ROOT)),quality_sha256=completion['fid_sha256'])
    return banks,sources


def installed_models(plan,rows):
    from safetensors.torch import load_file

    live,meta = {},{}
    expected = read(CONFIG.with_name('layer_metadata.json'))
    if len(expected)!=280 or sum(protected_text_kv(k) for k in expected)!=56:
        raise ValueError('Invalid archived PixArt projection scope')
    for name in [*NEW,'svd32']:
        pipe = load_pipeline('pixart')
        orig = target_layers(pipe.transformer)
        if set(orig)!=set(expected) or any(m.weight.dtype!=torch.bfloat16 for m in orig.values()):
            raise ValueError('Unexpected BF16 source model projections')
        if name=='bf16':
            kinds = {k:'bf16' for k in orig}
        else:
            installed = (replace_layers(pipe.transformer,STATE,'native') if name=='svd32' else
                         install_scope(pipe.transformer,STATE,'pixart','text_kv_bf16'))
            if set(installed)!=set(expected):
                raise ValueError('Incomplete native scope control')
            kinds = {k:v['execution_kind'] for k,v in installed.items()}
            for k,v in installed.items():
                if name==NEW[1] and protected_text_kv(k):
                    if (kinds[k]!='bf16_protected' or not v['original_module_restored']
                            or pipe.transformer.get_submodule(k) is not orig[k]):
                        raise ValueError('Cross-attention text K/V no longer original BF16')
                elif v!=expected[k]:
                    raise ValueError(f'Custom SVD32 state changed: {k}')
        del orig
        pipe.transformer.eval().requires_grad_(False)
        pipe.vae.eval().requires_grad_(False)
        meta[name] = dict(native=sum(k=='native_nvfp4' for k in kinds.values()),bf16=sum(k.startswith('bf16') for k in kinds.values()),
                          target_status_sha256=objhash(kinds))
        live[name] = pipe
    selection = read(PARENT/'selection.json')
    up = canonical_up(live['svd32'])
    if sha_tensor(up)!=plan['weights']['svd32'] or sha_tensor(canonical_up(live[NEW[1]]))!=plan['weights']['svd32']:
        raise ValueError('Original native terminal up changed')
    switches = {}
    for role,folder in parent.FITS.items():
        arm = plan['role_to_arm'][role]
        selection_receipt = selection['fits'][role]
        file = folder/'frozen_up.safetensors'
        ckpt = load_file(str(file))
        if (digest(file)!=selection_receipt['checkpoint_sha256'] or digest(folder/'fit_selection.json')!=selection_receipt['fit_selection_sha256']
                or sha_tensor(ckpt['logical_up'])!=plan['weights'][arm] or not torch.equal(ckpt['original_up'],up)):
            raise ValueError('Frozen FID/KID weights differ from original parent')
        if arm!='svd32' and arm not in switches:
            switches[arm] = InstalledUp(live['svd32'],up,ckpt['logical_up'])
    def ordinary(arm,row):
        if arm in switches:
            return switches[arm].render('ordinary_last_step',row)
        return generate_one(live[arm],'pixart',row,1024,20)
    # Check the same cached BF16 conditioning and exact generation runtime as the parent.
    embeds = ROOT/'artifacts/embeddings/pixart'
    execution = read(PARENT/'execution.json')
    if (objhash([digest(embeds/(encoder_cache_key(r)+'.pt')) for r in rows])!=execution['ordered_embedding_sha256']
            or execution['gpu']!=torch.cuda.get_device_name()):
        raise ValueError('Changed conditioning or device')
    record(OUT/'execution.json',dict(implementation_sha256=digest(OUT/'implementation.json'),parent_run=plan['parent_run'],
           numeric=plan['numeric'],gpu=torch.cuda.get_device_name(),scopes=meta,roles=plan['role_to_arm'],
           weights=plan['weights'],embedding_sha256=execution['ordered_embedding_sha256']),immutable=True)
    return ordinary,digest(OUT/'execution.json')


def image_path(arm,row):
    return OUT/'images'/arm/(row['filename']+'.png')


def row_ready(row,order,run):
    path = OUT/'rows'/(row['filename']+'.json')
    if not path.is_file():
        return False
    saved = read(path)
    if (saved['run']!=run or (saved['id'],saved['seed'],saved['order'])!=(row['id'],row['seed'],order)
            or set(saved['images'])!=set(NEW)):
        raise ValueError('Changed BF16 scope image receipt')
    return all(image_path(k,row).is_file() and saved['images'][k]==digest(image_path(k,row)) for k in NEW)


def render(ordinary,rows,plan,run):
    order = orders(rows,list(NEW),'scope_baselines/generate')
    if objhash(order)!=plan['generation_order_sha256']:
        raise ValueError('Unregistered supplementary generation order')
    for i,row in enumerate(rows):
        if row_ready(row,order[row['id']],run):
            continue
        images = {}
        for arm in order[row['id']]:
            im = ordinary(arm,row)
            if im.mode!='RGB' or im.size!=(1024,1024):
                raise ValueError('Unexpected ordinary PixArt RGB output')
            path = image_path(arm,row)
            path.parent.mkdir(parents=True,exist_ok=True)
            atomic_save_png(im,path)
            images[arm] = digest(path)
        record(OUT/'rows'/(row['filename']+'.json'),dict(run=run,id=row['id'],seed=row['seed'],order=order[row['id']],images=images))
        if (i+1)%50==0:
            print('PixArt BF16 and K/V controls',i+1,'/',len(rows),flush=True)
    if not all(row_ready(r,order[r['id']],run) for r in rows):
        raise ValueError('Incomplete supplementary images')
    return objhash([digest(OUT/'rows'/(r['filename']+'.json')) for r in rows])


def benchmark(ordinary,plan,rows,run):
    arms = plan['physical_arms']
    order = timing_order(rows,arms)
    if objhash(order)!=plan['timing_order_sha256']:
        raise ValueError('Changed preregistered timing order')
    out = OUT/'latency.json'
    if not out.exists():
        samples = {k:[] for k in arms}
        for i,row in enumerate(rows[:13]):
            for arm in order[row['id']]:
                exclusive()
                torch.cuda.synchronize()
                start = time.perf_counter()
                im = ordinary(arm,row)
                torch.cuda.synchronize()
                seconds = time.perf_counter()-start
                del im
                if i>=3:
                    samples[arm].append(dict(id=row['id'],seed=row['seed'],seconds=seconds))
        record(out,dict(run=run,warmup=3,timed=10,order=order,samples=samples,
                        median_seconds={k:median(v['seconds'] for v in vals) for k,vals in samples.items()}),immutable=True)
    timing = read(out)
    validate_timing(timing,arms,rows,run,order)
    return timing


def validate_timing(timing,arms,rows,run,order):
    if (timing['run']!=run or timing['order']!=order or set(timing['samples'])!=set(arms)
            or set(timing['median_seconds'])!=set(arms) or (timing['warmup'],timing['timed'])!=(3,10)):
        raise ValueError('Changed complete co-scheduled timing block')
    for k in arms:
        records = timing['samples'][k]
        sec = [v['seconds'] for v in records]
        if ([(s['id'],s['seed']) for s in records]!=[(r['id'],r['seed']) for r in rows[3:13]]
                or len(sec)!=10 or not np.isfinite(sec).all() or min(sec)<=0 or median(sec)!=timing['median_seconds'][k]):
            raise ValueError('Unmatched paired timing prompts, seeds or median')


def estimates(banks,roles,labels,timing,*,cache=None,feature_ids=None,group_hash=None):
    mat = banks['reference']
    arms = list(dict.fromkeys(roles.values()))
    scores,deleted = {},{}
    for arm in arms:
        key = ('/'.join(('scope-fid-delete',feature_ids[arm],feature_ids['reference'],group_hash))
               if cache is not None else None)
        if cache is not None and key in cache:
            full,drop = cache[key]
        else:
            full = fid_terms(banks[arm],mat)['fid']
            drop = [fid_terms(banks[arm][labels!=g],mat[labels!=g])['fid'] for g in range(10)]
            if cache is not None:
                cache[key] = [full,drop]
        scores[arm],deleted[arm] = full,np.array(drop)
    contrasts = {}
    order = ['kid','fid','svd32',NEW[1],NEW[0]]
    for j,left in enumerate(order):
        for right in order[j+1:]:
            a,b = roles[left],roles[right]
            delta = scores[a]-scores[b]
            ds = deleted[a]-deleted[b]
            se = float(np.sqrt(.9*np.square(ds-ds.mean()).sum()))
            width = t.ppf(.975,9)*se
            contrasts[f'{left}_minus_{right}'] = dict(candidate=a,control=b,delta=delta,delete_group_deltas=ds.tolist(),
                  se=se,approximate_t95=[delta-width,delta+width],speedup_vs_control=timing[b]/timing[a])
    return scores,contrasts


def execute(plan,rows,implementation):
    if not (PARENT/'completion.json').is_file():
        raise FileNotFoundError('Score and seal the parent FID/KID comparison first')
    exclusive()
    if '5090' not in torch.cuda.get_device_name() or torch.cuda.get_device_capability()!=(12,0):
        raise ValueError('This panel requires an RTX 5090')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = plan['numeric']['matmul_tf32']
    torch.backends.cudnn.allow_tf32 = plan['numeric']['cudnn_tf32']
    banks,sources = parent_banks(plan,rows)
    ordinary,run = installed_models(plan,rows)
    receipts = render(ordinary,rows,plan,run)
    timing = benchmark(ordinary,plan,rows,run)
    ev = ImageEvaluator(device='cuda',batch_size=8)
    for arm in NEW:
        file = OUT/'features'/(arm+'.npz')
        imgs = [image_path(arm,row) for row in rows]
        metadata = dict(run=run,source=arm,ordered_receipts_sha256=receipts)
        with score_precision():
            cache_features(file,ev,rows,imgs,plan['scorer'],metadata)
        banks[arm] = verified_bank(file,rows,imgs,dict(plan['scorer'],**metadata))
        sources[arm] = dict(path=str(file.relative_to(ROOT)),sha256=digest(file))
    scores,contrast = estimates(banks,plan['role_to_arm'],groups(rows),timing['median_seconds'])
    report = OUT/'comparison.json'
    record(report,dict(n=400,run=run,protocol_sha256=digest(OUT/'protocol.json'),sources=sources,scopes=read(OUT/'execution.json')['scopes'],
           roles=plan['role_to_arm'],fid=scores,contrasts=contrast,median_seconds=timing['median_seconds'],
           speedup_vs_bf16={k:timing['median_seconds']['bf16']/v for k,v in timing['median_seconds'].items()},
           group_sha256=plan['delete_labels_sha256'],ordered_receipts_sha256=receipts,
           parent_completion_sha256=digest(PARENT/'completion.json'),latency_sha256=digest(OUT/'latency.json')),immutable=True)
    record(OUT/'completion.json',dict(status='measured',run=run,implementation_sha256=implementation,
           comparison_sha256=digest(report),latency_sha256=digest(OUT/'latency.json'),n=400,new_images=800,
           unique_timed_arms=len(plan['physical_arms'])),immutable=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepare',action='store_true',help='Register and bind code using CPU')
    args = p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan,rows = register()
        implementation = bind()
        if not args.prepare:
            execute(plan,rows,implementation)
