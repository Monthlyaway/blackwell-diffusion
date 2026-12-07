"""Replay two archived PixArt scale searches on their frozen local and image panels."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch
from torch.nn import functional as F

from blackwell_quant.artifacts import expand_state
from blackwell_quant.native import build_native
from blackwell_quant.quantizer import nvfp4
from deepcompressor.backend.nunchaku.utils import NunchakuWeightPacker
from pixart_archive_physical_identity import checkpoint
from pixart_archive_screen_features import OUT as ARCHIVE, ROOT, digest, read, rel, require
from pixart_terminal_scale import E2M1, unpack_weight, unpack_scales
from pixart_text_kv_calibrate import LAYERS, OUT as FIT
from pixart_text_kv_learning_curve import captions, increments
from search_fid_features import fid_terms
from search_gains import record

OUT = ARCHIVE / 'scale_pair'
METHODS = {'svd': 'svd_iter_r32', 'raw': 'i3_reference_mixed_selected', 'quant': 'i3_mixed_selected'}
PAIRS = (('raw','quant'), ('raw','svd'), ('quant','svd'))
TEACHER = ROOT / 'artifacts/models/pixart/transformer/diffusion_pytorch_model.safetensors'
EXTRACTION = ARCHIVE / 'extraction.json'
REFINE = ROOT / 'scripts/refine_scale_mixed.py'
LOAD = dict(weights_only=True, mmap=True, map_location='cpu')
PACK = NunchakuWeightPacker(4)
METRICS = ('calibration', 'heldout', 'heldout_allcall_selection')


def signed_states(receipt):
    sources = {k: checkpoint(receipt['arms'][name]) for k,name in METHODS.items()}
    names = set(sources['svd'][1])
    require(len(names)==280 and all(set(s[1])==names for s in sources.values()), 'Expected identical 280 layers')
    journal, provenance = {}, {}
    for k in ('raw','quant'):
        folder = sources[k][0]
        log, request = folder/'refinement.jsonl', folder/'refinement_request.json'
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        spec = read(request)
        require(len(rows)==280 and {r['layer']+'.pt' for r in rows}==names and all(r['request']==spec for r in rows)
                and Path(spec['baseline'])==sources['svd'][0] and Path(spec['output'])==folder
                and spec['source_sha256']==digest(REFINE) and spec['passes']==1
                and spec['activation']=={'raw':'reference','quant':'quantized'}[k], 'Unmatched historical search journal')
        journal[k] = {r['layer']:r for r in rows}
        provenance[k] = dict(journal=rel(log),journal_sha256=digest(log),request=spec,request_sha256=digest(request))
    differing = {k for k in provenance['raw']['request'] if provenance['raw']['request'][k]!=provenance['quant']['request'][k]}
    require(differing=={'output','activation'}, 'Scale proposals were not registered on the same basis')
    return sources, journal, provenance


def authenticated_layer(name, sources, journal):
    states = {}
    for key,(folder,files) in sources.items():
        f = folder/(name+'.pt')
        require(digest(f)==files[f.name], 'Different archived state '+str(f))
        states[key] = torch.load(f, **LOAD)
    base = states['svd']
    for key in ('raw','quant'):
        state, entry = states[key], journal[key][name]
        require(dict(layer=name, **state['refinement'])==entry and entry['baseline_sha256']==sources['svd'][1][name+'.pt']
                and Path(entry['baseline_artifact'])==sources['svd'][0]/(name+'.pt'), 'Unbound state or metrics')
        require(state['source_signature']==base['source_signature'] and state['source']==base['source']
                and state['model']==base['model']=='pixart' and state['layer']==base['layer']==name
                and state['permutation'] is base['permutation'] is None and state['config']['activation_outer']=='unit'
                and state['config']['effective_rank']==32 and not state['config']['spatial']
                and not state['config']['activation_round_scale_first']
                and all(torch.equal(state[f],base[f]) for f in ('up','down','smooth','heldout_indices')),
                'Changed basis or held-out rows at '+name)
        require(state['config']==dict(base['config'],method=METHODS[key],scale_mixed_refinement=True), 'Other configuration changed')
        for sig in state['source_signature']:
            stat = Path(sig['path']).stat()
            require((stat.st_size,stat.st_mtime_ns)==(sig['bytes'],sig['mtime_ns']), 'Changed activation capture')
        require(entry['validation_used_for_selection'] and not entry['image_search_or_test_used']
                and entry['baseline_fallback']==(max(entry['proposal_ratios'][1:])>=1), 'Inconsistent acceptance gate')
        selected = entry['baseline_metrics'] if entry['baseline_fallback'] else entry['proposal_metrics']
        require([state['metrics'][m] for m in METRICS]==selected and np.allclose(
            entry['proposal_ratios'], [p['mse']/max(b['mse'],1e-30) for p,b in zip(entry['proposal_metrics'],entry['baseline_metrics'],strict=True)],
            rtol=1e-12,atol=0), 'Inconsistent selected proxy metrics')
        if entry['baseline_fallback']:
            require(all(torch.equal(state[f].view(torch.uint8),base[f].view(torch.uint8))
                        for f in ('residual_nibbles','scales')) and torch.equal(state['global_scale'],base['global_scale']),
                    'Fallback did not preserve the baseline')
    first,second = states['raw'],states['quant']
    require(first['split']==second['split'] and all(torch.equal(first[f],second[f]) for f in
            ('calibration_indices','heldout_indices','allcall_heldout_indices')) and
            journal['raw'][name]['baseline_metrics']==journal['quant'][name]['baseline_metrics'], 'Unmatched proxy sample or target')
    return states


def physical(state,bias):
    logical = expand_state(state)
    wrapper = build_native(**{k:logical[k] for k in ('residual','scales','global_scale','smooth','down','up')},bias=bias)
    core = wrapper.native
    codes = unpack_weight(core.qweight)
    scales = unpack_scales(core.wscales)
    down = PACK.unpack_lowrank_weight(core.proj_down,down=True).contiguous()
    up = PACK.unpack_lowrank_weight(core.proj_up,down=False).contiguous()
    smooth = state['smooth'].bfloat16()
    alpha = float(core.wtscale)
    expected = state['residual_nibbles']
    symbols = torch.stack((expected & 15, expected >> 4),dim=-1).reshape_as(codes)
    require(torch.equal(codes,torch.tensor(E2M1)[symbols.long()]) and torch.equal(scales.view(torch.uint8),state['scales'].view(torch.uint8))
            and alpha==float(state['global_scale']) and torch.all(core.wcscales==1)
            and torch.equal(down,(state['down'].bfloat16().double()/smooth.double()).bfloat16())
            and torch.equal(up,state['up'].bfloat16())
            and torch.equal(core.smooth_factor,PACK.pack_scale(smooth.reshape(-1,1),group_size=-1).reshape(-1))
            and torch.equal(core.bias,PACK.pack_scale(bias.reshape(-1,1),group_size=-1).reshape(-1)),
            'CPU packer readback differs from the logical checkpoint')
    return dict(codes=codes.reshape(*scales.shape,16),scales=scales.view(torch.uint8),alpha=alpha,
                weight=(codes.reshape(*scales.shape,16)*(scales.float()*alpha).unsqueeze(-1)).reshape_as(codes),
                down=down.float(),up=up.float(),smooth=smooth.float())


def movement(a,b):
    changed_scale = a['scales']!=b['scales']
    changed_code = a['codes']!=b['codes']  # E2M1 signed zero is numerically equivalent.
    per_block = changed_code.sum(-1)
    return dict(groups=changed_scale.numel(),codes=changed_code.numel(),changed_scales=int(changed_scale.sum()),
                scales_left_higher=int((a['scales']>b['scales']).sum()),changed_codes=int(per_block.sum()),
                touched_blocks=int(((per_block>0)|changed_scale).sum()),changed_codes_same_scale=int(per_block[~changed_scale].sum()),
                changed_by_position=changed_code.sum((0,1)).tolist(),different_alpha=int(a['alpha']!=b['alpha']))


def caption_panel(receipt):
    plan = read(FIT/'protocol.json')
    p = FIT/'diagnostic_manifest.json'
    require(digest(TEACHER)==plan['teacher_sha256'] and digest(p)==plan['diagnostic_manifest_sha256']
            and digest(FIT/'fit_manifest.json')==plan['fit_manifest_sha256'], 'Changed BF16 teacher or masks')
    rows = read(p)
    diagnostic_ids = {r['id'] for r in rows}
    screen_ids = {r['id'] for r in read(ROOT/receipt['manifest'])}
    require(len(rows)==len(diagnostic_ids)==60 and sorted(Counter(r['category'] for r in rows).values())==[6]*10
            and not diagnostic_ids & {r['id'] for r in read(FIT/'fit_manifest.json')}
            and not diagnostic_ids & screen_ids, 'Overlapping feature and diagnostic panel')
    x,mass,ids,counts = captions(rows,TEACHER,plan)
    require(torch.allclose(mass.sum(0),torch.full((2,),30.,dtype=torch.float64)) and len(counts)==60, 'Incorrect branch weight')
    source_ids = {}
    for split in ('activations','heldout_activations'):
        f = ROOT/'artifacts/calibration/pixart'/split/'transformer_blocks.0.attn2.to_k.pt'
        meta = torch.load(f,**LOAD)['metadata']
        require(not diagnostic_ids & {r['id'] for r in meta['prompts']}, 'Overlap with scale-selection prompts')
        source_ids[split] = [r['id'] for r in meta['prompts']]
    return (x,mass,ids),dict(manifest=rel(p),sha256=digest(p),teacher_sha256=plan['teacher_sha256'],
                             protocol_sha256=digest(FIT/'protocol.json'),ordered_ids=[r['id'] for r in rows],
                             scale_input_prompt_ids=source_ids,valid_tokens_by_branch=np.asarray(counts).sum(0).tolist())


def replay(panel,physical_by_arm,weight,bias):
    x,mass,ids = panel
    sums = torch.zeros((60,2,3),dtype=torch.float64)
    base = physical_by_arm['svd']
    for sl in increments(0,len(x)):
        raw = x[sl].float()
        activation = nvfp4((raw/base['smooth']).bfloat16().float(),outer='unit',round_scale_first=False)
        hidden = (raw @ base['down'].T).bfloat16().float()
        update = hidden @ base['up'].T
        target = F.linear(x[sl],weight,bias).float()
        for i,p in enumerate(physical_by_arm.values()):
            residual = (activation @ p['weight'].T).bfloat16().float()
            residual = (residual+bias.float()).bfloat16().float()
            output = (residual+update).bfloat16().float()
            error = (output-target).double().square().mean(-1,keepdim=True)
            sums[:,:,i].index_add_(0,ids[sl],2*mass[sl]*error)
    return sums


def summarize_local(rows):
    result = {'layers':len(rows),'retention':dict(Counter(r['selection'] for r in rows)), 'proxy':{},'physical':{}}
    for j,view in enumerate(METRICS):
        total = sum(r['elements'][j] for r in rows)
        result['proxy'][view] = dict(
            elements=total,
            pooled={k:sum(r['mse'][k][j]*r['elements'][j] for r in rows)/total for k in METHODS},
            mean_layer={k:float(np.mean([r['mse'][k][j] for r in rows])) for k in METHODS},
            raw_better=sum(r['mse']['raw'][j]<r['mse']['quant'][j] for r in rows),
            equal=sum(r['mse']['raw'][j]==r['mse']['quant'][j] for r in rows))
    for a,b in PAIRS:
        key = a+'_'+b
        vals = [r['physical'][key] for r in rows]
        result['physical'][key] = {f:np.sum([v[f] for v in vals],axis=0).tolist() for f in vals[0]}
    return result


def image_metrics(receipt):
    arms = {**{k:receipt['arms'][v] for k,v in METHODS.items()},'bf16':receipt['arms']['bf16'],'real':receipt['reference']}
    banks = {}
    ids = [r['id'] for r in read(ROOT/receipt['manifest'])]
    for k,r in arms.items():
        path = ROOT/r['feature']
        require(digest(path)==r['feature_sha256'], 'Image bank changed for '+k)
        with np.load(path,allow_pickle=False) as f:
            require(f['ids'].tolist()==ids and f['features'].shape==(32,2048) and f['features'].dtype==np.float32
                    and json.loads(str(f['provenance']))['image_hashes']==r['image_hashes'], 'Wrong image feature alignment')
            banks[k] = f['features'].astype(np.float64)
    pairs = {}
    for a in ('raw','quant','svd','bf16'):
        for b in ('real','bf16','svd','quant'):
            if a==b or b+'_'+a in pairs: continue
            x,y = banks[a],banks[b]
            pairs[a+'_'+b] = dict(**fid_terms(x,y),mean_paired_squared_distance=float(((x-y)**2).sum(1).mean()))
    delete = []
    for i,id_ in enumerate(ids):
        keep = np.arange(len(ids))!=i
        raw,quant = [fid_terms(banks[k][keep],banks['real'][keep]) for k in ('raw','quant')]
        delete.append(dict(omitted=id_,raw=raw['fid'],quant=quant['fid'],delta=raw['fid']-quant['fid'],
                           delta_mean=raw['mean_squared_distance']-quant['mean_squared_distance'],
                           delta_cov=raw['covariance_distance']-quant['covariance_distance']))
    return dict(feature_sha256={k:r['feature_sha256'] for k,r in arms.items()},pairs=pairs,paired_leave_one_out=delete)


def analyze():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='', 'CPU-only analysis requires an empty CUDA_VISIBLE_DEVICES')
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    extraction = read(EXTRACTION)
    sources,journal,journals = signed_states(extraction)
    imgs = image_metrics(extraction)
    panel, panel_info = caption_panel(extraction)
    layers, groups, kv = {}, defaultdict(list), defaultdict(list)
    files = sorted(sources['svd'][1])
    with safe_open(TEACHER,framework='pt',device='cpu') as teacher:
        for i,file in enumerate(files):
            name = Path(file).stem
            family = name.split('.',2)[2]
            states = authenticated_layer(name,sources,journal)
            bias = teacher.get_tensor(name+'.bias').bfloat16()
            deploy = {key:physical(state,bias) for key,state in states.items()}
            measured = {k:[states[k]['metrics'][m]['mse'] for m in METRICS] for k in ('raw','quant')}
            measured['svd'] = [r['mse'] for r in journal['raw'][name]['baseline_metrics']]
            elements = [r['tokens']*r['outputs'] for r in journal['raw'][name]['baseline_metrics']]
            selection = '+'.join(k for k in ('raw','quant') if not journal[k][name]['baseline_fallback']) or 'neither'
            row = dict(selection=selection,elements=elements,mse=measured,
                       proposal_mse={k:[r['mse'] for r in journal[k][name]['proposal_metrics']] for k in ('raw','quant')},
                       global_scale={k:p['alpha'] for k,p in deploy.items()},
                       physical={a+'_'+b:movement(deploy[a],deploy[b]) for a,b in PAIRS})
            if name in LAYERS:
                y = replay(panel,deploy,teacher.get_tensor(name+'.weight').bfloat16(),bias)
                row['masked_mse'] = dict(zip(METHODS,y.mean(0).T.tolist(),strict=True))
                kv[name[-1]].append(y)
            layers[name] = row
            groups[family].append(row)
            if (i+1)%20==0: print(i+1,'/',len(files),flush=True)
    require(set(kv)=={'k','v'} and all(len(v)==28 for v in kv.values()), 'Incomplete K/V replay')
    replay_summary = {}
    for tag,mats in {**kv,'all':kv['k']+kv['v']}.items():
        y = torch.stack(mats)
        replay_summary[tag] = dict(mean=dict(zip(METHODS,y.mean((0,1)).T.tolist(),strict=True)),
               per_prompt=dict(zip(METHODS,y.mean(0).permute(2,0,1).tolist(),strict=True)),
               layers_raw_better=(y[:,:,:,1].mean(1)<y[:,:,:,2].mean(1)).sum(0).tolist(),
               prompts_raw_better=(y[:,:,:,1].mean(0)<y[:,:,:,2].mean(0)).sum(0).tolist(),layers=len(mats))
    report = dict(methods=METHODS,feature_archive=rel(EXTRACTION),extraction_sha256=digest(EXTRACTION),
           driver_sha256=digest(Path(__file__)),refinement_driver_sha256=digest(REFINE),source_journals=journals,
           checkpoints={k:extraction['arms'][m]['state_fingerprint'] for k,m in METHODS.items()},panel=panel_info,
           projections=dict(order=['negative','positive'],**replay_summary),image=imgs,pooled=summarize_local(list(layers.values())),
           families={key:summarize_local(v) for key,v in groups.items()},layers=layers)
    record(OUT/'analysis.json',report,immutable=True)
    return report


def render(r):
    imgs = r['image']['pairs']
    pool = r['pooled']
    moved = pool['physical']['raw_quant']
    delete = r['image']['paired_leave_one_out']
    changes = np.array([v['delta'] for v in delete])
    retain = pool['retention']
    common = retain['raw+quant']
    lines = [
        '# PixArt scale-search pair on the original 32-image screen', '',
        '“Raw” and “quant” identify the activation used to score scale proposals. Both deployments use native NVFP4 '
        'weights and activations. The raw objective uses X·Wq versus X·W, while the quant objective uses Xq·Wq '
        'versus X·W, with the smoothed residual target and identical single-pass candidate multipliers. '
        'Both acceptance gates score proposals using Xq and retain a layer only if it improves both held-out-view MSEs.', '',
        '## Generated image features', '',
        '| Checkpoint | Real FID32 | Mean term | Covariance term | FID32 to BF16 | FID32 to SVD32 |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for k in ('svd','quant','raw','bf16'):
        def distance(a,b):
            return 0.0 if a==b else (imgs.get(a+'_'+b) or imgs[b+'_'+a])['fid']
        t = imgs[k+'_real']
        lines.append(f"| {METHODS.get(k,k)} | {t['fid']:.4f} | {t['mean_squared_distance']:.4f} | "
                     f"{t['covariance_distance']:.4f} | {distance(k,'bf16'):.4f} | {distance(k,'svd'):.4f} |")
    terms = [imgs['raw_real'][k]-imgs['quant_real'][k] for k in ('fid','mean_squared_distance','covariance_distance')]
    lines += ['',f'The raw-minus-quant FID32 gap is {terms[0]:+.4f}, comprising {terms[1]:+.4f} in squared mean distance '
              f'and {terms[2]:+.4f} in covariance distance. Deleting each matched generated/real ID in turn gives 32 FID31 '
              f'gaps ranging from {changes.min():+.4f} to {changes.max():+.4f} (median {np.median(changes):+.4f}); '
              f'{int((changes<0).sum())}/32 favor raw. These overlapping deletions describe influence on the original '
              'screen. Raw was identified post hoc among 42 candidates, so this comparison needs independent confirmation.',
              '', '## Held-out layer proxies and deployed weights','',
              f'All 840 checkpoint layers were individually authenticated against three archived whole-state fingerprints. '
              f'Both journals match their 280 serialized layer decisions, common baseline hashes and held-out scores. '
              f'The two refinements use identical mixed training indices, 512-row held-out indices and all-call held-out '
              f'indices per layer. Their low-rank factors and smoothing tensors equal the baseline byte values. '
              f'Of 280 layers, both gates accepted {common}, only raw accepted {retain.get("raw",0)}, only quant accepted '
              f'{retain.get("quant",0)}, and both fell back on {retain.get("neither",0)}. The two validation views share '
              'the same held-out prompt source and were used to select whether to fall back.',
              '', '| View | Pooled SVD32 MSE | Raw MSE | Quant MSE | Raw better / tied / quant better (layers) |',
              '|---|---:|---:|---:|---|']
    for v,px in pool['proxy'].items():
        m = px['pooled']
        lines.append(f"| {v} | {m['svd']:.7g} | {m['raw']:.7g} | {m['quant']:.7g} | "
                     f"{px['raw_better']} / {px['equal']} / {280-px['raw_better']-px['equal']} |")
    lines += ['','Pooled MSE weights each saved scalar output equally using the row count times output width. '
              'The JSON also records equal-layer means, proposal and deployed MSEs, and per-layer decisions.',
              '',f"CPU repacking and decoding all three checkpoints found {moved['changed_scales']:,}/{moved['groups']:,} "
              f"({moved['changed_scales']/moved['groups']:.2%}) different raw-versus-quant E4M3 microscales and "
              f"{moved['changed_codes']:,}/{moved['codes']:,} ({moved['changed_codes']/moved['codes']:.2%}) different "
              f"E2M1 values, including {moved['changed_codes_same_scale']:,} on unchanged microscale positions. "
              f"Their tensor scale differs at {moved['different_alpha']} layers. Signed zeros compare equal.",
              '', '| Layer family (28 each) | Both / raw only / quant only / neither accepted | Changed scales | Changed E2M1 | '
              'Held-out MSE, raw / quant | All-call MSE, raw / quant |',
              '|---|---:|---:|---:|---:|---:|']
    for name,row in sorted(r['families'].items()):
        p = row['physical']['raw_quant']
        sel = row['retention']
        views = [row['proxy'][v]['pooled'] for v in METRICS[1:]]
        lines.append(f"| {name} | {' / '.join(str(sel.get(k,0)) for k in ('raw+quant','raw','quant','neither'))} | "
                     f"{p['changed_scales']/p['groups']:.2%} | {p['changed_codes']/p['codes']:.2%} | "
                     f"{views[0]['raw']:.5g} / {views[0]['quant']:.5g} | {views[1]['raw']:.5g} / {views[1]['quant']:.5g} |")
    n,p = r['panel']['valid_tokens_by_branch']
    lines += ['', '## Independent masked-text projection replay','',
              f'CPU replay used the same registered 60 prompts for every method and all 56 text K/V layers. '
              f'The panel contributes {n} unconditional and {p:,} valid conditional token occurrences. Each prompt, '
              'branch and layer gets equal weight. The unconditional branch repeats the empty caption. All methods use '
              'identical BF16 caption projections, original BF16 teacher matrices and biases. The replay reads back the '
              'actual CPU-repacked E2M1 weights, E4M3 microscales, FP32 outer scale and rounded low-rank factors, '
              'then models activation quantization and BF16 epilogue with FP32 matrix products. CUDA reduction order, '
              'reciprocal and fused accumulation can differ. No new GPU forward or trajectory was run.',
              '', '| Scope | Branch | SVD32 MSE | Raw MSE | Quant MSE | Layers favor raw |',
              '|---|---|---:|---:|---:|---:|']
    for k in ('k','v','all'):
        obj = r['projections'][k]
        for i,branch in enumerate(r['projections']['order']):
            m = obj['mean']
            lines.append(f"| {k} | {branch} | {m['svd'][i]:.6g} | {m['raw'][i]:.6g} | {m['quant'][i]:.6g} | "
                         f"{obj['layers_raw_better'][i]}/{obj['layers']} |")
    masked = r['projections']['all']
    positive = {k:v[1] for k,v in masked['mean'].items()}
    raw_baseline_gap = imgs['raw_real']['fid']-imgs['svd_real']['fid']
    lines += ['',f"On the positive-caption branch, raw reduces MSE by {1-positive['raw']/positive['quant']:.2%} "
              f"relative to quant. All {masked['layers']} K/V layers and {masked['prompts_raw_better'][1]}/60 "
              "prompts favor raw. The archived K and V family validation means instead favor quant on both views. "
              f"Relative to SVD32, raw raises positive-token K/V MSE by {positive['raw']/positive['svd']-1:.2%}, "
              f"while its screen FID changes by {raw_baseline_gap:+.4f}. Local MSE therefore orders the three "
              "checkpoints differently from image FID. The replay and archived views differ in caption population, "
              "masking, weighting and arithmetic, so this comparison cannot isolate the effect of masking alone."]
    fav = lambda d:'raw' if d['raw']<d['quant'] else ('quant' if d['quant']<d['raw'] else 'tie')
    fav_views = [fav(pool['proxy'][v]['pooled']) for v in METRICS[1:]]
    fav_replay = fav({k:float(np.mean(v)) for k,v in r['projections']['all']['mean'].items()})
    lines += ['',f'Across all layers the pooled selection-view MSEs favor {fav_views[0]} on sampled rows and {fav_views[1]} on all-call rows. '
              f'The equal-branch masked K/V replay favors {fav_replay}. The image FID32 favors raw. '
              'These comparisons describe one selected historical pair. They cannot identify which changed projection '
              'or denoising step caused the observed image-feature difference.', '',
              'Reproduce from the repository root.',
              '', '```sh', "env -u MKL_NUM_THREADS CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 "
              'PYTHONPATH=src:scripts:vendor/deepcompressor .venv/bin/python scripts/fid_research/pixart_archive_scale_pair.py',
              '```','']
    (OUT/'report.md').write_text('\n'.join(lines))


if __name__=='__main__':
    with torch.inference_mode():
        render(analyze())
