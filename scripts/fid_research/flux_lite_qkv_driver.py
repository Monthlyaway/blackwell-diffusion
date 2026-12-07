"""Run the preregistered shared native FLUX Lite input experiment, one stage per process."""
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
from importlib.metadata import version
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch

from flux_lite_qkv_protocol import ASSETS, HOLD, LOCAL, OUT, PUBLIC, ROOT, TRAIN, digest, read, require, seal
import flux_lite_public_native as public


def provenance():
    plan = read(OUT/'protocol.json')
    require(digest(TRAIN)==plan['train_source'] and digest(HOLD)==plan['holdout_source'] and
            digest(OUT/'train_manifest.json')==plan['train_manifest'] and digest(OUT/'input_audit.json')==plan['input_audit']
            and all(digest(PUBLIC/k)==v for k,v in plan['public'].items())
            and all(digest(ROOT/k)==v for k,v in plan['scripts'].items()), 'Changed preregistration')


def noise(backend):
    import torch
    from diffusers import FluxPipeline
    torch.set_num_threads(4)
    require((version('torch'),version('diffusers')) == (
        ('2.11.0+cu128','0.44.0.dev0') if backend=='lite' else ('2.7.0+cu128','0.35.1')), 'Wrong noise runtime')
    train=read(OUT/'train_manifest.json')
    source=PUBLIC/(backend+'_noise.json')
    methods=SimpleNamespace(vae_scale_factor=8,_prepare_latent_image_ids=FluxPipeline._prepare_latent_image_ids,
                            _pack_latents=FluxPipeline._pack_latents)
    hashes=[]; head=hashlib.sha256()
    for i,r in enumerate(train):
        gen=torch.Generator('cpu').manual_seed(r['seed'])
        pair=FluxPipeline.prepare_latents(methods,1,16,1024,1024,torch.bfloat16,torch.device('cpu'),gen)
        require(pair[0].shape==(1,4096,64) and pair[1].shape==(4096,3),'Unexpected CPU latent layout')
        h=hashlib.sha256()
        for x in pair:
            data=x.contiguous().view(torch.uint8).numpy().tobytes()
            h.update(data)
            if i<13:
                head.update(data)
        hashes.append(h.hexdigest())
    require(head.hexdigest()==read(source)['panels']['time']['packed_noise_and_ids_sha256'], 'Different public train prefix noise')
    info=dict(protocol=digest(OUT/'protocol.json'),source_noise=digest(source),rows=hashes,first13=head.hexdigest(),
              torch=version('torch'),diffusers=version('diffusers'))
    if backend=='lite':
        require(hashes==read(OUT/'official_noise.json')['rows'],'Different train noise across original and Lite')
    seal(OUT/(backend+'_noise.json'),info)


def binding():
    src=Path(__file__).parent
    paths=[src/('flux_lite_qkv_'+x+'.py') for x in ('protocol','driver','shared','smoke','score')]
    libs=ASSETS/'env/lib/python3.11/site-packages/diffusers'
    code=libs/'models/transformers/transformer_flux.py'
    upstream=ASSETS/'upstream'/('diffusers-'+read(PUBLIC/'lite_abi.json')['diffusers_revision'])/'src/diffusers'
    require(digest(code)==digest(upstream/'models/transformers/transformer_flux.py'),'Different installed attention implementation')
    vals=dict(protocol=digest(OUT/'protocol.json'),sources={str(p.relative_to(ROOT)):digest(p) for p in paths},
              runtime_sources={'transformer_flux.py':digest(code)},
              noise={a:digest(OUT/(a+'_noise.json')) for a in ('official','lite')})
    return vals


def controls():
    import torch
    public.exclusive()
    require(torch.cuda.current_stream()==torch.cuda.default_stream(),'Expected public default CUDA stream')


def deploy():
    from flux_lite_qkv_shared import fork_pipeline
    controls()
    pipe,runtime=public.load_pipeline('lite')
    alternate=fork_pipeline(pipe)
    runtime['noise_preflight_sha256']=digest(OUT/'lite_noise.json')
    return dict(separate=pipe,shared=alternate),runtime


def live_smoke(pipes,row):
    import torch
    from flux_lite_qkv_smoke import run
    expected=read(OUT/'lite_noise.json')['rows'][0]
    seen=[]
    def observe(fn):
        def traced(*args, **kwargs):
            pair=fn(*args, **kwargs)
            h=hashlib.sha256()
            for x in pair:
                h.update(x.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
            require(h.hexdigest()==expected, 'Changed ordinary sampler initial latent or position IDs')
            seen.append(h.hexdigest())
            return pair
        return traced
    with ExitStack() as stack:
        for p in pipes.values():
            stack.enter_context(patch.object(p,'prepare_latents',observe(p.prepare_latents)))
        details=run(pipes,row)
    require(len(seen)==3,'Missing initial-noise witness')
    return dict(**details,live_noise=seen)


def bound_rows(stage):
    source=read(OUT/'train_manifest.json') if stage in ('train','smoke') else read(PUBLIC/'quality_design.json')['rows']
    rows=source[:1] if stage=='smoke' else source
    for row in rows:
        require(digest(public.cached_path(row))==row['embedding_sha256'],'Changed public conditioning')
    return rows


def time_both(pipes,rows,roots,runtime):
    import torch
    p=OUT/'latency.json'
    if p.exists():
        rec=read(p)
        require(all(rec[k]==v for k,v in roots.items()) and rec['runtime']==runtime and rec['rows']==[r['id'] for r in rows],
                'Changed timing origin')
        return
    warm={a:[] for a in pipes}; measured={a:[] for a in pipes}
    pngs={a:[] for a in pipes}
    for i,r in enumerate(rows):
        for arm in (('separate','shared') if i%2==0 else ('shared','separate')):
            controls()
            torch.cuda.synchronize()
            t=time.perf_counter()
            im=public.image(pipes[arm],r)
            torch.cuda.synchronize()
            (warm if i<3 else measured)[arm].append(time.perf_counter()-t)
            public.schedule(pipes[arm])
            # These uninstrumented deploy calls are the first 13 quality renders. Persist them after the clock stops.
            path=LOCAL/'train'/arm/(r['filename']+'.png')
            public.png_save(im,path)
            pngs[arm].append(public.receipt(r,path,digest(path)))
    seal(p,dict(**roots,runtime=runtime,warmups=3,warmup_seconds=warm,seconds=measured,quality_pngs=pngs,rows=[r['id'] for r in rows],
                schedule=public.schedule(pipes['shared']),scope='Public cached BF16 embedding load+checks, H2D, four native '
                    'denoising steps, BF16 VAE and RGB PIL. PNG compression, model/switch construction and probes excluded.'))


def render(stage,pipes,rows,roots,runtime):
    arms=('separate','shared') if stage=='train' else ('shared',)
    entries={a:[] for a in arms}
    clock=read(OUT/'latency.json') if stage=='train' else None
    for i,r in enumerate(rows):
        order=arms if i%2==0 else tuple(reversed(arms))
        for arm in order:
            path=LOCAL/stage/arm/(r['filename']+'.png')
            mark=LOCAL/'receipts'/stage/arm/(r['filename']+'.json')
            key=dict(**roots,arm=arm,stage=stage,order=list(order))
            if not mark.exists():
                if stage=='train' and i<13:
                    row_receipt=public.receipt(r,path,digest(path))
                    require(row_receipt==clock['quality_pngs'][arm][i], 'Lost measured ordinary quality PNG')
                    observed=clock['schedule']
                else:
                    public.png_save(public.image(pipes[arm],r),path)
                    observed=public.schedule(pipes[arm])
                    row_receipt=public.receipt(r,path,digest(path))
                seal(mark,dict(**key,receipt=row_receipt,schedule=observed))
            saved=read(mark)
            current=public.receipt(r,path,digest(path))
            require(all(saved[k]==v for k,v in key.items()) and saved['receipt']==current,'Foreign physical PNG row')
            entries[arm].append(current)
        if (i+1)%16==0:
            print(stage,i+1,'/',len(rows),flush=True)
    schedule=dict(timesteps=[1000.,750.,500.,250.],sigmas=[1.,.75,.5,.25,0.])
    require(all(set((LOCAL/stage/a).glob('*.png'))=={ROOT/v['path'] for v in entries[a]} for a in arms),
            'Unexpected output PNG')
    seal(OUT/stage/'render.json',dict(**roots,stage=stage,arms=entries,runtime=runtime,schedule=schedule))


def run(stage):
    require(read(OUT/'implementation.json')==binding(),'Unsealed physical driver')
    roots=dict(protocol=digest(OUT/'protocol.json'),implementation=digest(OUT/'implementation.json'))
    if stage!='smoke':
        smoke=read(OUT/'smoke.json')
        require(all(smoke[k]==v for k,v in roots.items()),'Unbound native graph smoke')
        roots['smoke']=digest(OUT/'smoke.json')
    if stage=='holdout':
        selection=read(OUT/'selection.json')
        require(all(selection[k]==v for k,v in roots.items()) and selection['render']==digest(OUT/'train/render.json')
                and selection['latency']==digest(OUT/'latency.json') and selection['scorer']==digest(Path(__file__).with_name('flux_lite_qkv_score.py')),
                'Training decision not bound')
        scores=selection['scores']
        chosen=scores['shared']<scores['separate'] and selection['median_latency_ratio']<=1.05
        require(selection['winner']==('shared' if chosen else 'separate'), 'Wrong training winner')
        if not chosen:
            print('Training gate retained separate; no holdout rendering',flush=True)
            return
        require(read(PUBLIC/'extraction.json')['render']==digest(PUBLIC/'lite/render.json'), 'Waiting for public separate PNG extraction')
        roots['selection']=digest(OUT/'selection.json')
    rows=bound_rows(stage)
    pipes,runtime=deploy()
    if stage=='smoke':
        if not (OUT/'smoke.json').exists():
            seal(OUT/'smoke.json',dict(**roots,runtime=runtime,**live_smoke(pipes,rows[0])))
        return
    if stage=='train':
        time_both(pipes,rows[:13],roots,runtime)
    render(stage,pipes,rows,roots,runtime)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('noise','seal','smoke','train','holdout'))
    cli.add_argument('--backend',choices=('official','lite'),default='lite')
    args=cli.parse_args()
    provenance()
    public.offline()
    if args.stage=='noise':
        noise(args.backend)
    elif args.stage=='seal':
        seal(OUT/'implementation.json',binding())
    else:
        with (ASSETS/'.physical_execution.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args.stage)
