"""Schnell local teacher error by denoising call, on archived activations only."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.nn.functional import linear

from blackwell_quant.artifacts import _decode
from blackwell_quant.quantizer import nvfp4
from compare_flux_supervisors import label
from flux_feature_response import BASE, RUN, read_inputs
from flux_repeat_scale import archive
from search_fid_features import fid_terms
from search_fid_features import ROOT, digest


GROUPS = ROOT / 'artifacts/calibration/flux_fused/heldout_activations'
STATES = GROUPS.parent / 'svd_iter_r32'
CAPTURE = ROOT / 'results/flux/capture_heldout_activations_1024'
OUT = ROOT / 'results/flux/phase_local_error_v1'
DEPLOY = ROOT / 'results/flux/search1024/custom_svd_iter_r32'
OUTPUTS, ROWS = 96, 16


def read(path):
    return json.loads(path.read_text())


def verify_inputs():
    cfg = read(CAPTURE/'config.json')
    prompts = read(CAPTURE/'manifest.json')
    timestamped = [json.loads(s) for s in (CAPTURE/'samples.jsonl').read_text().splitlines()]
    if ([r['filename'] for r in prompts] != [r['filename'] for r in timestamped]
            or [r['seed'] for r in prompts] != [r['seed'] for r in timestamped]
            or not all(r['includes_capture_hooks'] for r in timestamped)
            or (cfg['denoising_steps'], cfg['execution_kind'], cfg['sample_count']) != (4, 'bf16', 8)
            or prompts != read(ROOT/cfg['manifest'])[cfg['offset']:cfg['offset']+len(prompts)]
            or (cfg['tokens'],cfg['resolution']) != (2048,1024)):
        raise ValueError('Unexpected prompt-major, single-image capture.')
    for file, sha in cfg['runtime_sha256'].items():
        if digest(ROOT/'src/blackwell_quant'/file) != sha:
            raise ValueError(f'Runtime provenance changed at {file}')
    group_meta = read(GROUPS/'manifest.json')
    design = read(RUN/'design.json')
    src = design['source']['custom']
    families = read(RUN/'custom/group_map.json')
    if set(group_meta['layers']) != set(families) or len(families)!=304 or sum(families.values())!=152:
        raise ValueError('Incomplete family map')
    images = {}
    for split in ('search','confirm'):
        rows = read(RUN/'custom'/split/label(BASE)/'manifest.json')
        for key in ('id','prompt','seed'):
            keyset = lambda cohort: {r[key].strip().casefold() if key=='prompt' else r[key] for r in cohort}
            images[f'{split}_{key}_overlap'] = len(keyset(rows) & keyset(prompts))
        images[f'{split}_prompt_seed_overlap'] = len(
            {(r['prompt'],r['seed']) for r in rows} & {(r['prompt'],r['seed']) for r in prompts})
    fp = {}
    for name, sig in group_meta['output_signatures'].items():
        path = GROUPS/(name+'.pt')
        if (sig['bytes'],sig['mtime_ns']) != (path.stat().st_size,path.stat().st_mtime_ns):
            raise ValueError(f'Capture changed at {name}')
        fp[name+'.pt'] = digest(STATES/(name+'.pt'))
    fphash = hashlib.sha256(json.dumps(fp,sort_keys=True).encode()).hexdigest()
    if Path(src['states'])!=STATES or fphash!=src['state_fingerprint']:
        raise ValueError('Weight bank differs from the native FID campaign')
    return families,prompts,images,fphash


def reduce_rows(x):
    return x.reshape(8,4,ROWS,-1).double().mean((2,3)).numpy()


def group_measurement(name, prompts, gain_values):
    cap = torch.load(GROUPS/(name+'.pt'),map_location='cpu',weights_only=True,mmap=True)
    st = torch.load(STATES/(name+'.pt'),map_location='cpu',weights_only=True,mmap=True)
    x, w = cap['x'], cap['weight']
    info, cfg = cap['token_info'], st['config']
    if (cap['metadata']['prompts']!=prompts or info['calls']!=32 or info['steps']!=4
            or info['sampling']!='uniform rows per full denoising call'
            or x.shape!=(2048,w.shape[1]) or cap['profiles'].shape!=(4,w.shape[1])
            or st['layer']!=name or st['method']!='svd_iter_r32' or st['permutation'] is not None
            or cfg['activation_outer']!='unit' or cfg['activation_round_scale_first'] or cfg['spatial']
            or not st['residual_storage']['exact_float32_roundtrip']
            or list(w.shape)!=st['residual_storage']['shape']):
        raise ValueError(f'Row alignment/quantizer mismatch at {name}')
    # Fixed, separated rows spanning every denoising call. Select one output per
    # equally sized stratum with a group-specific deterministic random position.
    tokens = torch.arange(ROWS)*(64//ROWS)+(64//ROWS)//2
    x = x.reshape(8,4,64,-1)[:,:,tokens].reshape(8*4*ROWS,-1)
    if w.shape[0]%OUTPUTS or 64%ROWS:
        raise ValueError('Unequal output or input strata')
    seed = int(hashlib.sha256(name.encode()).hexdigest()[:8],16)
    strat = w.shape[0]//OUTPUTS
    ix = torch.arange(OUTPUTS)*strat + torch.randint(strat,(OUTPUTS,),generator=torch.Generator().manual_seed(seed))
    s = st['residual_storage']
    residual = _decode(st['residual_nibbles'][ix],st['scales'].view(torch.uint8)[ix].view(torch.float8_e4m3fn),
                       st['global_scale'],(OUTPUTS,w.shape[1]),s['scale_floor'])
    smooth = st['smooth'].bfloat16()
    down = (st['down'].bfloat16().double()/smooth.double()).bfloat16()
    up = st['up'][ix].bfloat16()
    xf = x.float()
    teacher = linear(xf,w[ix].float())
    bias = cap['bias'][ix].float() if cap['bias'] is not None else 0.
    main = linear(nvfp4(x/smooth,outer='unit',round_scale_first=False).float(),residual)
    hidden = linear(xf,down.float()).bfloat16().float()
    low = linear(hidden,up.float())
    err = main+low-teacher
    metrics = dict(teacher_energy=reduce_rows((teacher+bias).square()),
                   base_error=reduce_rows(err.square()),lowrank_energy=reduce_rows(low.square()),
                   lowrank_error_dot=reduce_rows(low*err),input_energy=reduce_rows(xf.square()))
    for g in gain_values:
        branch = linear(hidden,(up.float()*g).bfloat16().float())
        metrics[f'error_{g}'] = reduce_rows((main+branch-teacher).square())
    return metrics


def listfloats(array):
    return np.asarray(array,dtype=float).tolist()


def phase_report(m, mask):
    # Each group uses one denominator across all 8 prompts and 4 phases.
    den = m['teacher_energy'][mask].mean((1,2),keepdims=True)
    cube = m['base_error'][mask]/den
    low = m['lowrank_energy'][mask]/den
    cross = m['lowrank_error_dot'][mask]/den
    per = cube.mean(1)
    teacher = m['teacher_energy'][mask].mean(1)
    inp = m['input_energy'][mask].mean(1)
    err = m['base_error'][mask].mean(1)
    def first_over_later(a):
        return a[:,0]/a[:,1:].mean(1)
    x_corr = spearmanr(first_over_later(inp), first_over_later(err)).statistic
    y_corr = spearmanr(first_over_later(teacher), first_over_later(err)).statistic
    shares = per / per.sum(1,keepdims=True)
    # Descriptive least-squares optima of an ideal continuously scaled branch.
    # The gain sweep instead measures BF16 rounding of the packed-up branch.
    def opt(lo, co):
        return 1-co/lo
    per_prompt_opt = opt(low.mean(0),cross.mean(0))
    gain = opt(low.mean((0,1)),cross.mean((0,1)))
    per_prompt_energy = cube.mean(0)
    phase = cube.mean((0,1))
    return dict(groups=int(mask.sum()),step_error_over_group_mean_teacher_energy=listfloats(phase),
            relative_mse_over_same_step_teacher_energy=listfloats((err/teacher).mean(0)),
            corr_across_groups_first_over_later_input_energy_vs_mse=float(x_corr),
            corr_across_groups_first_over_later_teacher_energy_vs_mse=float(y_corr),
            step_share=listfloats(phase/phase.sum()),median_within_group_share=listfloats(np.median(shares,axis=0)),
            group_peak_step_counts=np.bincount(per.argmax(1),minlength=4).tolist(),
            prompt_peak_step_counts=np.bincount(per_prompt_energy.argmax(1),minlength=4).tolist(),
            per_prompt_step_error=listfloats(per_prompt_energy),continuous_local_optimal_gain=listfloats(gain),
            per_prompt_optimal_gain=listfloats(per_prompt_opt))


def report_all(names, family, points, image_scores, m, feats):
    reports = {}
    for fi, family_name in enumerate(('attention','feedforward')):
        for stack in ('all','dual','single'):
            mask = family==fi
            if stack!='all':
                mask = mask & np.array([name.startswith('single_')==(stack=='single') for name in names])
            reports[f'{family_name}_{stack}'] = phase_report(m,mask)
    den = m['teacher_energy'].mean((1,2),keepdims=True)
    baseline = (m['base_error']/den).mean()
    group_id = np.arange(len(names))
    rows=[]
    for point in points:
        error = np.stack([m[f'error_{g}'] for g in point])[family,group_id]
        mse = error/den
        d = feats[point].astype(np.float64)-feats[BASE].astype(np.float64)
        rows.append(dict(gains=list(point),fid128=float(image_scores[point]['fid']),
                         mean_group_normalized_mse=float(mse.mean()),delta_mse=float(mse.mean()-baseline),
                         phase_mse=listfloats(mse.mean((0,1))),
                         mean_squared_inception_displacement=float(np.mean(np.sum(d*d,axis=-1)))))
    a = np.array([[r[k] for k in ('mean_group_normalized_mse','fid128','mean_squared_inception_displacement')]
                  for r in rows if tuple(r['gains'])!=BASE])
    compare = dict(points=rows,nonbase_count=len(a),
                   nonbase_rankcorr_mse_fid=float(spearmanr(a[:,0],a[:,1]).statistic),
                   nonbase_rankcorr_mse_feature_displacement=float(spearmanr(a[:,0],a[:,2]).statistic))
    return reports,compare


def terminal_teacher_comparison():
    # The original BF16 bank and these five native banks used the same CPU extractor.
    # Perform all three comparisons in that common extractor, including real FID.
    cpu = ROOT/'artifacts/fid_features/search128'
    teacher = ROOT/'results/flux/search1024/bf16'
    rows = read(teacher/'manifest.json')
    cfg = read(teacher/'config.json')
    if (rows != read(RUN/'custom/search'/label(BASE)/'manifest.json') or len(rows)!=128
            or (cfg['denoising_steps'],cfg['resolution'],cfg['execution_kind'])!=(4,1024,'bf16')):
        raise ValueError('Incompatible teacher cohort')
    def images(directory):
        return [directory/'images'/(r['filename']+'.png') for r in rows]
    def policy(meta):
        return {k:v for k,v in meta.items() if k not in ('source','config_sha256','image_hashes')}
    fp = cpu/'flux/bf16.npz'
    tp,tm = archive(fp,rows,images(teacher),digest(teacher/'config.json'))
    rp = cpu/'real.npz'
    ref,rm = archive(rp,rows,[Path(r['reference_image']) for r in rows])
    if policy(tm)!=policy(rm):
        raise ValueError('Mismatched real and BF16 extractor')
    native = {}
    paths = [fp,rp,teacher/'config.json',teacher/'manifest.json']
    for rec in read(RUN/'rounds/0.json')['realized_search_scores']:
        pt = tuple(rec['gains'])
        folder = RUN/'custom/search'/label(pt)
        if read(folder/'manifest.json')!=rows:
            raise ValueError('Native prompt order differs from BF16')
        path = ROOT/'artifacts/fid_features/flux_repeat_scale'/(label(pt)+'.npz')
        arr,meta = archive(path,rows,images(folder),digest(folder/'config.json'))
        if policy(meta)!=policy(tm):
            raise ValueError('Mismatched CPU native and BF16 extractor')
        native[pt] = arr.astype(float)
        paths.append(path)
    base = native[BASE]
    teacher_mse = np.square(base-tp).sum(axis=1)
    rows_out = []
    for pt,features in native.items():
        mse = np.square(features-tp).sum(axis=1)
        rows_out.append(dict(gains=list(pt), fid_real=fid_terms(features,ref)['fid'],
                             frechet_to_bf16=fid_terms(features,tp)['fid'],mean_squared_l2_to_bf16=float(mse.mean()),
                             prompts_closer_to_bf16_than_base=int((mse<teacher_mse).sum())))
    return dict(points=rows_out,sources={str(p.relative_to(ROOT)):digest(p) for p in paths},feature_policy=policy(tm))


def replay_geometry():
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers.pipelines.flux.pipeline_flux import calculate_shift, retrieve_timesteps
    from importlib.util import find_spec
    # Inspect sources of the installed Nunchaku wheel and installed diffusion pipeline.
    site = Path(find_spec('diffusers').origin).parent.parent
    filenames = ['diffusers/pipelines/flux/pipeline_flux.py',
                 'diffusers/schedulers/scheduling_flow_match_euler_discrete.py',
                 'nunchaku/models/linear.py','nunchaku/ops/fused.py','nunchaku/ops/gemm.py',
                 'nunchaku/models/transformers/transformer_flux_v2.py']
    scheduler_cfg = ROOT/'artifacts/models/flux/scheduler/scheduler_config.json'
    sch = FlowMatchEulerDiscreteScheduler.from_config(read(scheduler_cfg))
    geometry = read(ROOT/'artifacts/models/flux/transformer/config.json')
    vae = read(ROOT/'artifacts/models/flux/vae/config.json')
    vae_scale = 2**(len(vae['block_out_channels'])-1)
    packed_tokens = (1024//(2*vae_scale))**2
    mu = calculate_shift(packed_tokens,sch.config.base_image_seq_len,sch.config.max_image_seq_len,
                         sch.config.base_shift,sch.config.max_shift)
    ts,steps = retrieve_timesteps(sch,4,'cpu',sigmas=np.linspace(1,1/4,4),mu=mu)
    if steps!=4 or sch.config.stochastic_sampling or geometry['guidance_embeds']:
        raise ValueError('Unexpected Schnell schedule/conditioning')
    return dict(scheduler=type(sch).__name__,timesteps=listfloats(ts),sigmas=listfloats(sch.sigmas),
                packed_shape=[1,packed_tokens,geometry['in_channels']],
                prefix_bf16_latent_bytes_per_prompt=2*packed_tokens*geometry['in_channels'],
                kernels_verified_on_gpu_in_this_study=False,
                sources={str(site/f):digest(site/f) for f in filenames},
                config_sources={str(p.relative_to(ROOT)):digest(p) for p in
                     (scheduler_cfg,ROOT/'artifacts/models/flux/transformer/config.json',ROOT/'artifacts/models/flux/vae/config.json')})


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    if torch.cuda.is_initialized():
        raise RuntimeError('CPU experiment only')
    fam, prompts, overlap, fp = verify_inputs()
    features, _, scores, _, source = read_inputs()
    points = list(scores)
    gains = sorted(set(g for p in points for g in p))
    names = sorted(fam)
    groups = []
    for i,name in enumerate(names):
        groups.append(group_measurement(name,prompts,gains))
        if (i+1)%32==0:
            print(i+1, len(names), flush=True)
    m = {k:np.array([r[k] for r in groups]) for k in groups[0]}
    labels = np.array([fam[k] for k in names])
    phase, compare = report_all(names,labels,points,scores,m,features)
    deploy = read(DEPLOY/'layer_metadata.json')
    bytes_by_family = [sum(deploy[n]['physical_out']*deploy[n]['physical_rank']*2 for n in names if fam[n]==f)
                       for f in (0,1)]
    paths = [CAPTURE/'manifest.json',CAPTURE/'samples.jsonl',CAPTURE/'config.json',
             GROUPS/'manifest.json',RUN/'selection.json',DEPLOY/'layer_metadata.json',
             ROOT/'results/flux_fused_numeric_svd_r32.json',ROOT/'scripts/run_experiments.py',
             ROOT/'scripts/validate_flux_fused.py',ROOT/'scripts/fid_research/search_flux_gains.py',
             ROOT/'src/blackwell_quant/runtime.py',ROOT/'src/blackwell_quant/artifacts.py',
             ROOT/'src/blackwell_quant/quantizer.py', Path(__file__).resolve()]
    num = read(ROOT/'results/flux_fused_numeric_svd_r32.json')
    if num['status']!='passed' or len(num['numeric'])!=len(names) or set(n['name'] for n in num['numeric'])!=set(names):
        raise ValueError('Missing archived native numerical validation')
    report=dict(group_count=len(names),captured_prompts=prompts,overlap=overlap,
                sampling=dict(groups=304,rows_per_call=ROWS,available_rows_per_call=64,output_strata=OUTPUTS,
                              calls_per_group=32,group_weight='equal per-group normalization by 4-step 8-prompt mean teacher energy'),
                activation_and_weight_provenance='teacher BF16 inputs; native-convention simulated projections; SVD32',
                numeric_native_reference_prior_max_relative_mse=max(r['native_vs_reference']['relative_mse'] for r in num['numeric']),
                gain_reference_origins=['states were cast BF16 by exporter; packed BF16 up scaled then rounded BF16',
                'low-rank residual activation convention follows existing numeric reference; no native call in this study'],
                phase=phase,per_setting_comparison=compare,extra_prepacked_up_bytes=dict(zip(('attention','feedforward'),bytes_by_family)),
                sources={str(p.relative_to(ROOT)):digest(p) for p in paths},weight_fingerprint=fp,
                search_sources=source,matched_image_teacher=terminal_teacher_comparison(),
                replay=replay_geometry(),cuda_initialized=torch.cuda.is_initialized())
    OUT.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(OUT/'per_group.npz',names=np.array(names),families=labels,**m)
    report['raw_sha256'] = digest(OUT/'per_group.npz')
    (OUT/'measurements.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('Wrote', OUT)


if __name__=='__main__':
    main()
