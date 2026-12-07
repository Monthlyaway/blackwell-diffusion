"""Capture one released trajectory per train row, decode its candidates, then run ordinary confirmation."""
import argparse
from contextlib import ExitStack
import fcntl
from functools import wraps
import hashlib
from importlib.metadata import version
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

import flux_lite_public_native as public
from flux_quadrature_native import (TerminalQuadratureScheduler, add_contrast, decode, from_history,
                                    learn_geometry, schedule_check, tensor_sha, trajectory_stats)
from flux_quadrature_protocol import (ARMS, LOCAL, OUT, ROOT, SCHEDULE, SHARED, bound, digest,
                                      read, require, rows, seal)
from pixart_terminal_gradient import save_tensors


def implementation():
    from diffusers import FluxPipeline, FlowMatchEulerDiscreteScheduler
    import inspect
    src = Path(__file__).parent
    local = [src / ('flux_quadrature_'+f+'.py') for f in ('protocol','native','driver','score')]
    local += [Path(public.__file__), ROOT/'src/blackwell_quant/runtime.py']
    return dict(protocol=digest(OUT/'protocol.json'),sources={str(p.relative_to(ROOT)):digest(p) for p in local},
                packages={p:version(p) for p in ('torch','diffusers','nunchaku')},
                pipeline=digest(Path(inspect.getfile(FluxPipeline))),
                euler_scheduler=digest(Path(inspect.getfile(FlowMatchEulerDiscreteScheduler))))


def roots():
    require(implementation()==read(OUT/'implementation.json'), 'Unsealed quadrature runtime')
    return {k:digest(OUT/(k+'.json')) for k in ('protocol','implementation')}


def png_path(split, arm, row):
    return LOCAL / split / arm / (row['filename'] + '.png')


def image_receipt(row, path):
    return public.receipt(row, path, digest(path))


def controls():
    public.exclusive()
    torch.set_num_threads(4)
    require(torch.cuda.get_device_capability() == (12,0) and '5090' in torch.cuda.get_device_name(), 'Expected SM120 RTX 5090')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True


def pipeline(precision):
    from diffusers import FlowMatchEulerDiscreteScheduler
    from blackwell_quant.runtime import load_pipeline
    controls()
    if precision == 'native':
        pipe, rt = public.load_pipeline('official')
    else:
        model = read(OUT/'protocol.json')['bf16']
        require(all(digest(public.BASE/k) == h for k,h in model.items()), 'Changed BF16 component')
        pipe = load_pipeline('flux')
        require(type(pipe.transformer).__name__ == 'FluxTransformer2DModel' and all(
                p.dtype == torch.bfloat16 and p.device.type == 'cuda' for p in pipe.transformer.parameters()),
                'Wrong BF16 deployment')
        rt = dict(torch=version('torch'), diffusers=version('diffusers'), device=torch.cuda.get_device_name(), checkpoint=model)
    require(type(pipe.scheduler) is FlowMatchEulerDiscreteScheduler and pipe.vae_scale_factor == 8, 'Wrong original scheduler')
    return pipe, rt


@torch.inference_mode()
def observe(pipe, row, expected_noise):
    sch = pipe.scheduler
    step = sch.step
    prepare = pipe.prepare_latents
    history = []
    pending = []
    post = []
    data = {}
    @wraps(prepare)
    def initial(*args, **kwargs):
        pair = prepare(*args, **kwargs)
        sha = hashlib.sha256()
        for t in pair:
            sha.update(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
        require(sha.hexdigest() == expected_noise, 'Different initial noise or position IDs')
        data['initial'] = pair[0].detach().cpu().clone()
        return pair
    def denoised(module, args, output):
        require(not pending and isinstance(output,tuple) and len(output) == 1, 'Unexpected denoiser calls')
        pending.append(output[0])
    @wraps(step)
    def capture(v,t,x,*args,**kwargs):
        require(len(pending) == 1 and v.is_set_to(pending.pop()) and v.shape == x.shape == (1,4096,64)
                and v.dtype == x.dtype == torch.bfloat16 and len(history) < 4, 'Wrong actual scheduler input')
        require(tensor_sha(x) == (post[-1] if post else tensor_sha(data['initial'])), 'Broken observed Euler trajectory')
        history.append(v.detach().cpu().clone())
        out = step(v,t,x,*args,**kwargs)
        post.append(tensor_sha(out[0]))
        if len(post) == 4:
            data['stock'] = out[0].detach().cpu().clone()
        return out
    with ExitStack() as stack:
        stack.enter_context(patch.object(pipe, 'prepare_latents', initial))
        stack.enter_context(patch.object(sch, 'step', capture))
        stack.callback(pipe.transformer.register_forward_hook(denoised).remove)
        im = public.image(pipe,row)
    schedule_check(sch)
    require(len(history) == 4 and not pending and sch.step_index == 4, 'Incomplete native trajectory')
    return dict(**data,velocity=torch.stack(history),post=post), im


def capture():
    identity = roots()
    rr = rows('train')
    noise = read(SHARED/'official_noise.json')['rows']
    pipe, runtime = pipeline('native')
    records = []
    for i, row in enumerate(rr):
        src = LOCAL/'capture'/(row['filename']+'.pt')
        png = png_path('train','stock',row)
        receipt = LOCAL/'capture'/(row['filename']+'.json')
        key = dict(**identity, id=row['id'], seed=row['seed'], noise=noise[i])
        if not receipt.exists():
            data,im = observe(pipe,row,noise[i])
            save_tensors(src,data)
            public.png_save(im,png)
            seal(receipt,dict(**key,tensors=digest(src),stock=image_receipt(row,png),
                              statistics=trajectory_stats(data['velocity'],data['stock'])))
        record = read(receipt)
        require(all(record[k] == v for k,v in key.items()) and record['tensors'] == digest(src)
                and record['stock'] == image_receipt(row,png), 'Foreign native capture or PNG')
        records.append(record)
        if (i+1)%16 == 0:
            print('capture',i+1,'/',len(rr),flush=True)
    seal(OUT/'capture.json', dict(**identity,runtime=runtime,schedule=SCHEDULE,records=records))
    geometry = learn_geometry([r['statistics'] for r in records])
    seal(OUT/'geometry.json',dict(**identity,capture=digest(OUT/'capture.json'),n=len(rr),**geometry))


def geometry_roots():
    ident = roots()
    geometry = read(OUT/'geometry.json')
    require(all(geometry[k] == v for k,v in ident.items()) and geometry['capture'] == digest(OUT/'capture.json'),
            'Changed training velocity geometry')
    return dict(**ident,geometry=digest(OUT/'geometry.json')),geometry


@torch.inference_mode()
def train():
    ident, geometry = geometry_roots()
    rr = rows('train')
    cap = read(OUT/'capture.json')
    pipe, runtime = pipeline('native')
    require(runtime == cap['runtime'], 'Changed native capture deployment')
    vae, processor, config = pipe.vae, pipe.image_processor, pipe.scheduler.config
    images = {a:[] for a in ARMS}
    ratios = {a:[] for a in ARMS}
    b = np.asarray(geometry['coefficients'])
    for i,(r,rec) in enumerate(zip(rr,cap['records'],strict=True)):
        mark = LOCAL/'train/receipts'/(r['filename']+'.json')
        raw = LOCAL/'capture'/(r['filename']+'.pt')
        key = dict(**ident,id=r['id'],seed=r['seed'],capture=rec['tensors'])
        stock_png = png_path('train','stock',r)
        require(rec['tensors'] == digest(raw) and rec['stock'] == image_receipt(r,stock_png), 'Changed shared native prefix')
        if not mark.exists():
            data = torch.load(raw, map_location='cuda',weights_only=True)
            bank = list(data['velocity'].unbind())
            stock = from_history(config,data['initial'],bank,data['post'])
            require(torch.equal(stock,data['stock']), 'Replayed terminal latent differs')
            with Image.open(stock_png) as original:
                same = decode(vae,processor,stock)
                require(same.mode == original.mode == 'RGB' and same.size == original.size == (1024,1024)
                        and same.tobytes() == original.tobytes(), 'Stock decoded RGB differs from ordinary pipeline')
            collected = {'stock':rec['stock']}
            ratio = {'stock':0.}
            for arm,alpha in ARMS.items():
                if alpha == 0:
                    continue
                corrected = add_contrast(stock, bank, (alpha*b).tolist())
                rel = float((corrected.float()-stock.float()).norm() / stock.float().norm())
                require(0 <= rel <= .045, 'Realized training RMS exceeds preregistered bound')
                png = png_path('train',arm,r)
                public.png_save(decode(vae,processor,corrected), png)
                collected[arm] = image_receipt(r,png)
                ratio[arm] = rel
            seal(mark,dict(**key,images=collected,relative_rms=ratio,stock_replay_exact=True))
        receipt = read(mark)
        require(all(receipt[k] == v for k,v in key.items()) and receipt['stock_replay_exact'], 'Foreign decoded row')
        for arm in ARMS:
            item = image_receipt(r,png_path('train',arm,r))
            require(item == receipt['images'][arm], 'Decoded PNG changed')
            images[arm].append(item)
            ratios[arm].append(receipt['relative_rms'][arm])
        if (i+1)%16 == 0:
            print('train',i+1,'/',len(rr),flush=True)
    seal(OUT/'train/render.json', dict(**ident,stage='train',arms=images,relative_rms=ratios,schedule=SCHEDULE,
                                      stock_exact_rgb_rows=len(rr),runtime=cap['runtime']))


def selected():
    ident, geometry = geometry_roots()
    p = OUT/'selection.json'
    rec = read(p)
    scores = rec['scores']
    require(all(rec[k] == v for k,v in ident.items()) and rec['render'] == digest(OUT/'train/render.json')
            and rec['scorer'] == digest(Path(__file__).with_name('flux_quadrature_score.py'))
            and set(scores) == set(ARMS) and all(np.isfinite(list(scores.values())))
            and rec['winner'] == min(ARMS,key=scores.__getitem__) and rec['alpha'] == ARMS[rec['winner']],
            'Unbound FID128 selection')
    return dict(**ident,selection=digest(p)), (rec['alpha']*np.asarray(geometry['coefficients'])).tolist()


@torch.inference_mode()
def checked_image(pipe,row,coeff):
    from diffusers import FlowMatchEulerDiscreteScheduler
    sch = pipe.scheduler
    step = sch.step
    witness = FlowMatchEulerDiscreteScheduler.from_config(sch.config)
    witness.set_timesteps(sigmas=SCHEDULE['sigmas'][:-1],device='cuda')
    history, errors = [], []
    calls = []
    @wraps(step)
    def watch(v,t,x,*args,**kwargs):
        history.append(v.detach().clone())
        baseline = witness.step(v,t,x,return_dict=False)[0]
        actual = step(v,t,x,*args,**kwargs)
        want = add_contrast(baseline,history,coeff) if len(history)==4 else baseline
        require(torch.equal(want,actual[0]), 'Ordinary scheduler did not apply the frozen terminal update')
        errors.append(int(torch.count_nonzero(baseline != actual[0])))
        return actual
    with ExitStack() as stack:
        stack.enter_context(patch.object(sch,'step',watch))
        stack.callback(pipe.transformer.register_forward_hook(lambda *args: calls.append(1)).remove)
        image = public.image(pipe,row)
    require(len(calls) == len(history) == 4 and errors[:3] == [0]*3 and
            bool(errors[-1]) == any(coeff), 'Wrong ordinary four-call physical trace')
    return image, dict(denoiser_calls=len(calls),changed_bf16_words=errors)


def holdout(precision):
    ident, coeff = selected()
    marker = OUT/'holdout'/(precision+'.json')
    if not any(coeff):
        seal(marker,dict(**ident,precision=precision,skipped=True))
        return
    rr = rows('holdout')
    pipe, runtime = pipeline(precision)
    original = pipe.scheduler
    corrected = TerminalQuadratureScheduler.from_config(original.config)
    corrected.configure(coeff)
    schedulers = dict(stock=original,corrected=corrected)
    clockfile = OUT/('latency_'+precision+'.json')
    labels = {a:precision+'_'+a for a in schedulers}
    key = dict(**ident,precision=precision,runtime=runtime)
    def setup(a):
        pipe.scheduler = schedulers[a]
    if not clockfile.exists():
        warm = {a:[] for a in schedulers}
        hot = {a:[] for a in schedulers}
        files = {a:[] for a in schedulers}
        orders = []
        for i,r in enumerate(rr[:13]):
            order = list(schedulers) if i%2 == 0 else list(reversed(schedulers))
            orders.append(order)
            for a in order:
                public.exclusive()
                setup(a)
                torch.cuda.synchronize()
                start = time.perf_counter()
                image = public.image(pipe,r)
                torch.cuda.synchronize()
                (warm if i<3 else hot)[a].append(time.perf_counter()-start)
                schedule_check(pipe.scheduler)
                file = png_path('holdout',labels[a],r)
                public.png_save(image,file)
                files[a].append(image_receipt(r,file))
        seal(clockfile,dict(**key,rows=[r['id'] for r in rr[:13]],orders=orders,warmup_seconds=warm,seconds=hot,
                           pngs=files,scope='Cached conditioning load through four native/BF16 denoiser calls and RGB '
                           'PIL. Synchronize both ends; exclude PNG compression, scheduler construction and probes.'))
    clock = read(clockfile)
    require(all(clock[k] == v for k,v in key.items()), 'Changed held-out latency session')
    arms = {v:[] for v in labels.values()}
    checks = {}
    for i,r in enumerate(rr):
        for a in (list(schedulers) if i%2 == 0 else list(reversed(schedulers))):
            label = labels[a]
            png = png_path('holdout',label,r)
            mark = LOCAL/'holdout/receipts'/label/(r['filename']+'.json')
            base = dict(**ident,id=r['id'],seed=r['seed'],arm=label)
            if not mark.exists():
                diag = None
                if i < 13:
                    require(image_receipt(r,png) == clock['pngs'][a][i], 'Timed PNG changed')
                else:
                    setup(a)
                    if i == 13:
                        im,diag = checked_image(pipe,r,coeff if a=='corrected' else [0.]*4)
                    else:
                        im = public.image(pipe,r)
                    schedule_check(pipe.scheduler)
                    public.png_save(im,png)
                seal(mark,dict(**base,item=image_receipt(r,png),diagnostic=diag))
            saved = read(mark)
            current = image_receipt(r,png)
            require(all(saved[k] == v for k,v in base.items()) and saved['item'] == current, 'Changed ordinary heldout row')
            arms[label].append(current)
            if i == 13:
                checks[label] = saved['diagnostic']
                require(checks[label]['denoiser_calls'] == 4, 'No physical four-forward witness')
        if (i+1)%16 == 0:
            print('holdout',precision,i+1,'/',len(rr),flush=True)
    seal(marker,dict(**key,arms=arms,schedule=SCHEDULE,clock=digest(clockfile),diagnostics=checks))


def combine():
    ident, coeff = selected()
    records = {p:read(OUT/'holdout'/(p+'.json')) for p in ('native','bf16')}
    require(all(all(r[k] == v for k,v in ident.items()) and r['precision'] == p for p,r in records.items()),
            'Different held-out precision selection')
    if any(coeff):
        require(all(r['schedule'] == SCHEDULE and r['clock'] == digest(OUT/('latency_'+p+'.json'))
                    for p,r in records.items()), 'Unbound held-out physical deployment')
        images = {arm:paths for r in records.values() for arm,paths in r['arms'].items()}
    else:
        require(all(r['skipped'] for r in records.values()), 'Stock gate should skip both precisions')
        images = {}
    seal(OUT/'holdout/render.json',dict(**ident,stage='holdout',arms=images,schedule=SCHEDULE,
         precision_receipts={p:digest(OUT/'holdout'/(p+'.json')) for p in records}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('seal','capture','train','native','bf16','combine'))
    stage = parser.parse_args().stage
    bound()
    if stage == 'seal':
        seal(OUT/'implementation.json',implementation())
    else:
        with (OUT/'.generation.lock').open('a') as locked:
            fcntl.flock(locked,fcntl.LOCK_EX | fcntl.LOCK_NB)
            if stage in ('capture','train','combine'):
                {'capture':capture,'train':train,'combine':combine}[stage]()
            else:
                holdout(stage)
