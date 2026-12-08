"""Deploy the frozen T5-conditioned rank-32 gain on ordinary four-step FLUX.1-schnell."""
import argparse
import fcntl
from importlib.metadata import distribution, version
from inspect import getfile, unwrap
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from benchmark_frozen_runs import exclusive
from blackwell_quant.flux_fused import install_flux_groups
from blackwell_quant.runtime import generate_one, load_pipeline
from compare_flux_supervisors import row_hash
import flux_context_gain as fit
import flux_dev_prompt_deployment as gain
from flux_dev_prompt_gain_confirm256 import session
import pixart_kv_fid_search as clock
from search_flux_gains import native_groups, save, source_metadata
from single_image_io import atomic_save_png
from verify_flux_prompt_gain import digest, read, require

ROOT = fit.ROOT
OUT = ROOT/'results/flux/context_gain_confirm2000_v1'
DESIGN = fit.design_path('schnell')
EXPLORE = fit.PANELS['schnell']
HOLDOUT = ROOT/'results/fid_protocol/verification2000.json'
FINAL = ROOT/'results/fid_protocol/final5000.json'
ARMS = ['unit', 'challenger', 'adaptive']


def sealed(path, value):
    save(path, value, immutable=True)


def describe():
    design = read(DESIGN)
    training = read(fit.OUT/'selection.json')
    params = training['models']['schnell']
    source = design['source']
    require(design['model'] == 'schnell' and design['train_base'] == 'custom'
            and (design['resolution'],design['steps'],design['guidance'],design['text_length'],design['batch_size'])
            == (1024,4,0.,256,1), 'Different registered FLUX system')
    require(params['fit']['winner'] == 'adaptive' and len(params['folded']['weights']) == 4096
            and params['checkpoint']['checkpoint_sha256'] == source['official']['native_checkpoint_sha256']
            and params['checkpoint']['source'] == source['official']['encoder_provenance']['sha256']
            and training['protocol_sha256'] == digest(fit.OUT/'protocol.json'), 'Changed T5 fit')
    rows = read(EXPLORE)
    held = read(HOLDOUT)
    offline = read(fit.OUT/'routes_schnell.json')
    require(len(rows) == 256 and len(held) == 2000 and offline['ids'] == [r['id'] for r in rows]
            and offline['selection'] == digest(fit.OUT/'selection.json')
            and offline['manifest'] == digest(EXPLORE), 'Changed panels or exploratory routes')
    other = held + read(FINAL)
    for k in ('id','filename','prompt','reference_image'):
        require({r[k] for r in rows}.isdisjoint(r[k] for r in other), 'Clock overlaps a quality panel')
    smoke = sorted(i for route in (False, True) for i in
                   [j for j, g in enumerate(offline['adaptive']) if g == route][:2])
    require(len(smoke) == 4, 'Need two physical probes per endpoint')
    files = [Path(__file__),Path(fit.__file__),Path(gain.__file__),Path(clock.__file__),
             Path(clock.timing_order.__code__.co_filename),Path(clock.validate_timing.__code__.co_filename),
             Path(source_metadata.__code__.co_filename),Path(getfile(unwrap(install_flux_groups))),
             Path(clock.orders.__code__.co_filename),Path(row_hash.__code__.co_filename),Path(fit.policy.__file__),
             Path(generate_one.__code__.co_filename),Path(atomic_save_png.__code__.co_filename),
             Path(exclusive.__code__.co_filename),Path(session.__code__.co_filename),
             DESIGN,EXPLORE,HOLDOUT,FINAL,fit.OUT/'selection.json',fit.OUT/'routes_schnell.json',
             fit.DONOR['schnell']/'holdout_sources.json',OUT/'intent.json']
    dist = distribution('nunchaku')
    package = {str(p):digest(Path(dist.locate_file(p))) for p in dist.files
               if str(p) in ('nunchaku/models/linear.py','nunchaku/models/transformers/transformer_flux_v2.py')
               or (str(p).startswith('nunchaku/_C.') and str(p).endswith('.so'))}
    require(len(package) == 3, 'Incomplete native extension binding')
    spec = dict(sources={str(p.resolve().relative_to(ROOT)):digest(p) for p in files}, wheel=package,
                components=design['base_component_hashes'], packages=design['package_versions'],
                checkpoint=source['official']['native_checkpoint_sha256'], custom=source['custom'],
                behavior='One native 304-group SVD32 model. Multiply only 152 BF16 FF proj_up matrices by '
                         '1 or 1.0625 using FP32 then cast. Every adaptive call installs all 152 matrices.',
                predictor='Read the same BF16 T5 cache as inference once, reduce all 256 positions in FP64, '
                          'dot the folded linear weights, high iff signed FID cost < 0.',
                timing='First 13 exploratory rows, 3 warmup and 10 timed calls per arm interleaved. '
                       'Cache read, CPU route, adaptive endpoint copy, H2D, denoiser, VAE and PIL in timer. '
                       'Static installation outside timer. No PNG encode, T5 encoder or model loading in timer.',
                smoke_indices=smoke, clock_order=clock.timing_order(rows,ARMS),
                quick_manifest=digest(EXPLORE), quality_manifest=digest(HOLDOUT),
                groups=304, ff_groups=152, resolution=1024, steps=4, guidance=0., text_length=256, batch=1)
    sealed(OUT/'native_protocol.json',spec)
    return design, params, rows, offline, smoke


class Deployment(gain.Deployment):
    """Share static activation and runtime accounting with the native dev implementation."""
    def __init__(self, design, params):
        exclusive()
        require(torch.cuda.get_device_capability() == (12,0) and '5090' in torch.cuda.get_device_name(),
                'Expected an RTX 5090')
        source = design['source']
        require(source_metadata('schnell',Path(source['custom']['source_config'])) == source,
                'Changed custom iterative SVD32 calibration or native checkpoint')
        for filename, sha in design['base_component_hashes'].items():
            require(digest(ROOT/'artifacts/models/flux'/filename) == sha, 'Changed '+filename)
        require(all(version(p) == v for p,v in design['package_versions'].items()), 'Changed runtime package')
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = design['generator_tf32']['matmul']
        torch.backends.cudnn.allow_tf32 = design['generator_tf32']['cudnn']
        self.encoder = source['official']['encoder_provenance']['sha256']
        self.model = dict(weights=np.asarray(params['folded']['weights'], dtype=np.float64),
                          intercept=float(params['folded']['intercept']))
        require(self.model['weights'].shape == (4096,) and np.isfinite(self.model['weights']).all()
                and np.isfinite(self.model['intercept']), 'Invalid folded T5 regressor')
        self.pipe = load_pipeline('flux',native_checkpoint=source['checkpoint_path'])
        custom = source['custom']
        installed = install_flux_groups(self.pipe.transformer,custom['states'],custom['groups'])
        layers = native_groups(self.pipe.transformer)
        self.gains = gain.Gains(layers)
        require(len(installed) == len(layers) == 304 and set(installed) == set(layers)
                and len(self.gains.targets) == 152, 'Unexpected native rank32 coverage')
        self.arm = None
        self.last_route = None
        self.trace = None
        self.capture_condition = False

    @torch.inference_mode()
    def image(self, arm, row):
        require(self.arm == arm and arm in ARMS, 'Wrong installed method')
        embeddings = fit.read_text('schnell',row,self.encoder)
        require(set(embeddings) == {'prompt_embeds','pooled_prompt_embeds'}, 'Different FLUX pipeline input')
        self.last_route = None
        if arm == 'adaptive':
            x = embeddings['prompt_embeds'][0].mean(dim=0,dtype=torch.float64).numpy()
            cost = float(fit.policy.response(x[None,:],self.model)[0])
            require(np.isfinite(cost), 'Nonfinite T5 routing score')
            high = cost < 0.
            self.gains.install(high)
            self.last_route = dict(id=row['id'],challenger=high,cost=cost)
            if self.capture_condition:
                self.last_route['t5_bf16_sha256'] = fit.array_hash(embeddings['prompt_embeds'][0].view(torch.uint16).numpy())
            if self.trace is not None:
                self.trace.append(self.last_route)
        image = self.pipe(**{k:v.to('cuda') for k,v in embeddings.items()}, height=1024, width=1024,
                          num_inference_steps=4, guidance_scale=0., max_sequence_length=256,
                          generator=torch.Generator(device='cpu').manual_seed(row['seed'])).images[0]
        require(self.pipe.num_timesteps == 4 and image.mode == 'RGB' and image.size == (1024,1024),
                'Unexpected native pipeline output')
        return image


def check_route(item, row, expected, value):
    require(item['id'] == row['id'] and type(item['challenger']) is bool and type(expected) is bool
            and item['challenger'] == expected == (value < 0) == (item['cost'] < 0)
            and np.isfinite(value) and np.isfinite(item['cost']) and abs(item['cost'] - value) < 1e-8,
            'Online T5 route differs from frozen offline route for '+row['id'])


def pixels(a,b):
    left, right = np.asarray(a),np.asarray(b)
    require(left.shape == right.shape == (1024,1024,3) and left.dtype == right.dtype == np.uint8,
            'Invalid diagnostic image')
    delta = left.astype(np.float32)-right
    return dict(exact=bool(np.array_equal(left,right)), rms_0_255=float(np.sqrt(np.mean(delta**2))),
                mean_abs_0_255=float(np.abs(delta).mean()), max_abs_0_255=int(np.abs(delta).max()))


def smoke_time(design,params,rows,offline,indices):
    if (OUT/'native_timing.json').exists():
        check_clock(rows)
        return
    protocol = digest(OUT/'native_protocol.json')
    ident = session()
    trial = OUT/'native_clock_sessions'/ident
    source_rows = read(fit.DONOR['schnell']/'holdout_sources.json')['rows']
    sealed(trial/'execution.json',dict(protocol=protocol,session=ident))
    live = Deployment(design,params)
    smoke = []
    live.capture_condition = True
    for i in indices:
        row = rows[i]
        high = offline['adaptive'][i]
        arm = 'challenger' if high else 'unit'
        # Start each probe from the opposite state so a missing switch cannot pass readback.
        live.activate('unit' if high else 'challenger')
        live.activate('adaptive')
        dynamic = live.image('adaptive',row)
        route = live.last_route
        check_route(route,row,high,offline['predicted_cost'][i])
        require(route['t5_bf16_sha256'] == offline['conditions']['rows'][i]['t5_bf16_sha256'],
                'Smoke used different cached T5 input')
        installed = live.gains.high if high else live.gains.unit
        require(all(torch.equal(a,b) for a,b in zip(live.gains.targets,installed,strict=True)),
                'Readback differs from predicted physical BF16 endpoint')
        live.activate(arm)
        forced = generate_one(live.pipe,'flux',row,1024,4)
        repeated = generate_one(live.pipe,'flux',row,1024,4)
        origin = source_rows[i]
        require(origin['id'] == row['id'] and origin['seed'] == row['seed'], 'Different archived smoke prompt')
        archive = origin['images'][arm]
        require(digest(ROOT/archive['image']) == archive['image_sha256'], 'Changed archival endpoint PNG')
        with Image.open(ROOT/archive['image']) as old:
            cross = pixels(dynamic,old)
        images = {}
        for name,image in [('adaptive',dynamic),('forced',forced),('forced_repeat',repeated)]:
            path = trial/'smoke_images'/name/(row['filename']+'.png')
            path.parent.mkdir(parents=True,exist_ok=True)
            atomic_save_png(image,path)
            images[name] = dict(path=str(path.relative_to(ROOT)),sha256=digest(path))
        smoke.append(dict(**route,seed=row['seed'],forced_arm=arm,readback_exact=True,
                          dynamic_forced=pixels(dynamic,forced),forced_repeat=pixels(forced,repeated),
                          dynamic_archived=cross,archived=archive['image_sha256'],images=images))
    sealed(trial/'smoke.json',dict(protocol=protocol,session=ident,rows=smoke))
    # Record only the current complete timing block, even if a previous process crashed mid-clock.
    run = digest(trial/'execution.json')
    live.trace = []
    live.capture_condition = False
    clock.benchmark(trial,live,rows,ARMS,run)
    require(len(live.trace) == 13, 'Incomplete online routes for paired clock')
    for i,item in enumerate(live.trace):
        check_route(item,rows[i],offline['adaptive'][i],offline['predicted_cost'][i])
    sealed(trial/'runtime.json',live.runtime())
    raw = read(trial/'latency.json')
    # Both top-level markers point to the same independently verified process.
    # Re-publish a complete new block if a prior process exited between these two markers.
    save(OUT/'native_smoke.json',read(trial/'smoke.json'))
    sealed(OUT/'native_timing.json',dict(**raw,session=ident,protocol=protocol,smoke=digest(trial/'smoke.json'),
           raw_sha256=digest(trial/'latency.json'),runtime_sha256=digest(trial/'runtime.json'),routes=live.trace))
    check_clock(rows)


def check_clock(rows):
    t = read(OUT/'native_timing.json')
    trial = OUT/'native_clock_sessions'/t['session']
    require(t['raw_sha256'] == digest(trial/'latency.json') and t['runtime_sha256'] == digest(trial/'runtime.json')
            and t['run'] == digest(trial/'execution.json') and t['protocol'] == digest(OUT/'native_protocol.json')
            and read(trial/'execution.json') == dict(protocol=t['protocol'],session=t['session'])
            and t['smoke'] == digest(trial/'smoke.json') == digest(OUT/'native_smoke.json'), 'Changed native clock')
    raw = read(trial/'latency.json')
    require(all(t[k] == v for k,v in raw.items()), 'Changed published timing samples')
    clock.validate_timing(raw,ARMS,rows,t['run'],clock.timing_order(rows,ARMS))
    smoke = read(trial/'smoke.json')
    offline = read(fit.OUT/'routes_schnell.json')
    indices = read(OUT/'native_protocol.json')['smoke_indices']
    require(len(t['routes']) == 13 and len(smoke['rows']) == 4
            and smoke['session'] == t['session'] and smoke['protocol'] == t['protocol'], 'Wrong smoke or clock session')
    for i,r in enumerate(t['routes']):
        check_route(r,rows[i],offline['adaptive'][i],offline['predicted_cost'][i])
    for i,item in zip(indices,smoke['rows'],strict=True):
        check_route(item,rows[i],offline['adaptive'][i],offline['predicted_cost'][i])
        require(item['t5_bf16_sha256'] == offline['conditions']['rows'][i]['t5_bf16_sha256']
                and item['seed'] == rows[i]['seed'] and item['readback_exact'] is True
                and set(item['images']) == {'adaptive','forced','forced_repeat'}, 'Incomplete smoke')
        for data in item['images'].values():
            require(digest(ROOT/data['path']) == data['sha256'], 'Changed native smoke image')
    return t


def physical_row(folder, row, high, cost, condition_sha, run, live=None, ident=None):
    name = row['filename']
    require(name == Path(name).name and name not in ('','.','..'), 'Unsafe row filename')
    image = folder/'images/adaptive'/(name+'.png')
    receipt = folder/'rows'/(name+'.json')
    if receipt.is_file():
        old = read(receipt)
        require(old['run'] == run and old['id'] == row['id'] and old['seed'] == row['seed']
                and old['filename'] == name and old['t5_bf16_sha256'] == condition_sha, 'Foreign row receipt or prompt condition')
        check_route(old,row,high,cost)
        if image.exists() and old['png_sha256'] == digest(image):
            return digest(receipt),old['session']
    require(live is not None and ident is not None, 'Missing or damaged ordinary PNG or row receipt: '+name)
    live.activate('adaptive')
    result = live.image('adaptive',row)
    route = live.last_route
    check_route(route,row,high,cost)
    require(route['t5_bf16_sha256'] == condition_sha,'Native generator read a different T5 input')
    image.parent.mkdir(parents=True,exist_ok=True)
    atomic_save_png(result,image)
    save(receipt,dict(**route,seed=row['seed'],filename=name,run=run,png_sha256=digest(image),session=ident))
    return digest(receipt),ident


def generation(design,params,clock_rows,*,verify):
    check_clock(clock_rows)
    rows, route = read(HOLDOUT),read(OUT/'routes.json')
    require(route['selection'] == digest(fit.OUT/'selection.json') and route['panel'] == digest(HOLDOUT)
            and route['intent'] == digest(OUT/'intent.json') and route['implementation'] == digest(OUT/'implementation.json')
            and route['ids'] == [r['id'] for r in rows] and len(set(route['ids'])) == len(rows) == 2000
            and len({r['filename'] for r in rows}) == len(rows), 'Wrong verification panel')
    high, scores = route['adaptive'], route['predicted_cost']
    require(len(high) == len(scores) == len(rows) and all(type(x) is bool for x in high)
            and np.isfinite(scores).all() and np.array_equal(np.asarray(scores) < 0, high), 'Invalid offline routing')
    sealed(OUT/'native_execution.json',dict(protocol=digest(OUT/'native_protocol.json'),clock=digest(OUT/'native_timing.json'),
           intent=digest(OUT/'intent.json'),routes=digest(OUT/'routes.json'),manifest=digest(HOLDOUT),arm='adaptive'))
    run = digest(OUT/'native_execution.json')
    folder = OUT/'ordinary'
    verify = verify or (OUT/'native_generation.json').is_file()
    ident = None if verify else session()
    live = None if verify else Deployment(design,params)
    if live is not None:
        live.capture_condition = True
        sealed(OUT/'native_sessions'/(ident+'.json'),dict(run=run,session=ident,runtime=live.runtime()))
    receipts, sessions = [],set()
    for i,(row,chosen,cost,condition) in enumerate(zip(rows,high,scores,route['conditions']['rows'],strict=True)):
        require(condition['id'] == row['id'] and condition['cache_key'] == fit.encoder_cache_key(row),
                'Misaligned offline T5 input')
        sha,owner = physical_row(folder,row,chosen,cost,condition['t5_bf16_sha256'],run,live,ident)
        receipts.append(sha)
        sessions.add(owner)
        if live is not None and (i+1)%100 == 0:
            print('schnell T5 native',i+1,'/',len(rows),flush=True)
    names = {r['filename'] for r in rows}
    require({p.stem for p in (folder/'rows').glob('*.json')} == names
            and {p.stem for p in (folder/'images/adaptive').glob('*.png')} == names, 'Extra files in ordinary generation')
    session_files = {}
    for owner in sorted(sessions):
        path = OUT/'native_sessions'/(owner+'.json')
        meta = read(path)
        require(meta['run'] == run and meta['session'] == owner, 'Missing physical generation session')
        session_files[owner] = digest(path)
    sealed(OUT/'native_generation.json',dict(run=run,n=len(rows),ordered_receipts_sha256=row_hash(receipts),
           sessions=session_files,challenger_count=sum(high)))
    if verify:
        sealed(OUT/'native_verified.json',dict(generation=digest(OUT/'native_generation.json'),n=len(rows),
               timing=digest(OUT/'native_timing.json'),protocol=digest(OUT/'native_protocol.json')))


def main(stage):
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.native.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        design,params,rows,offline,smoke = describe()
        if stage == 'smoke-time':
            smoke_time(design,params,rows,offline,smoke)
        if stage in ('generate','verify'):
            if stage == 'verify':
                require((OUT/'native_generation.json').is_file(), 'Complete native generation before verification')
            generation(design,params,rows,verify=stage == 'verify')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('register','smoke-time','generate','verify'))
    main(parser.parse_args().stage)
