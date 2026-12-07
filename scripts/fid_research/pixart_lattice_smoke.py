"""Measure the fused PixArt hybrid kernel before spending paired image-FID queries."""
import argparse
from collections import Counter
import fcntl
import hashlib
import inspect
import os
from pathlib import Path
from uuid import uuid4

from PIL import Image
import torch

from benchmark_frozen_runs import exclusive
from blackwell_quant.research.lattice_down import DEFAULT_LIBRARY, quantize_lattice_down
from blackwell_quant.runtime import encoder_cache_key
from single_image_io import atomic_save_png
import pixart_kv_fid_search as kv
import pixart_lattice_gauge as gauge
from pixart_lattice_tile_oracle import compare
import pixart_rank32_atomic_lattice as pilot

ROOT, read, sha, require, freeze = pilot.ROOT, pilot.read, pilot.sha, pilot.require, kv.record
OUT = ROOT / 'results/pixart/rank32_lattice_smoke_v1'
MODES = ('release','plain','hybrid')
ATTEMPTS = ('a','b')


def store(path, value):
    freeze(path,value,immutable=True)


def prepare():
    gauges = gauge.load_gauges()
    diag_path = gauge.OUT/'results.json'
    diagnostics = read(diag_path)
    require(sha(diag_path)=='97972af92490cf6d235bb428d41591ef973b725659e864b06a9108267dcddef0',
            'Different held-out lattice mechanism evidence')
    clipped = sorted(n for n,v in diagnostics['layers'].items() if v['clipped']>0)
    protected = sorted(n for n in gauges['layers'] if n.endswith('.attn2.to_out.0'))
    require(len(protected)==28 and set(clipped)<=set(protected) and len(clipped)==5,'Unexpected projection groups')
    original = read(pilot.OUT/'design.json')
    probes = sorted(set(original['layers'])|set(clipped))
    rows = read(ROOT/'artifacts/data/calibration.json')
    by_id = {r['id']:r for r in rows}
    cohort = [by_id[k] for k in original['ids']['train']+original['ids']['heldout']]
    require(len(cohort)==len({r['id'] for r in cohort})==16,'Wrong QDiff mechanical probes')
    spec = dict(model='PixArt-Σ',resolution=1024,steps=20,guidance=4.5,device='NVIDIA GeForce RTX 5090',
        modes=list(MODES), probes=probes, calibration_confirm_ids=[r['id'] for r in cohort[8:]],
        timing_ids=[r['id'] for r in cohort[:13]], protected=protected, source=sha(diag_path), gauges=sha(gauge.OUT/'gauges.json'),
        partials='For each of the 12 pilot layers and all five observed cross-O clips, use all 640 recorded held-out '
         'BF16 input tokens. Mask other 128-wide K tiles to zero and call the original wheel on the folded DOWN. '
         'Accumulate the rounded, bounded tile results in int64. Require bit-exact fused hidden, FP4 codes and '
         'E4M3 scales across eight actual calls. The five cross-O probes test the kernel although deployment routes '
         'all 28 such sites to a fixed K-order reduction.',
        repeat='Two different GPU processes create fresh pipelines. For the same eight QDiff inputs, run three '
         'modes with fixed identical seeds; reverse within-prompt ordering between sessions. Store RGB hashes '
         'and lossless PNGs. No candidate, time step or headroom is chosen on these samples.',
        trace='Profile one complete denoiser call inside an ordinary hybrid image. Require 252 fused lattice quantizations, '
         '28 original FP4 quantizations, 28 fixed DOWN overwrites and 280 original native FP4 GEMMs. No INT4 GEMM.',
        clock='Dedicated interleaved 3 warmups and 10 timed ordinary synchronized calls per mode in session B '
         'on the same 13 QDiff prompts, all parameter installation and disk output outside the clock.',
        gate='All mechanical checks pass, hybrid PNG pixel bytes match across two processes for all eight prompts, '
         'and median hybrid seconds/image <= 1.05 times release. Ordinary release repeatability is measured but '
         'does not control allocation. No FID or final5000 image/feature access in this study.')
    store(OUT/'protocol.json',spec)
    return cohort,spec


def binding(rows, spec):
    import pixart_lattice_deployment as deploy
    from blackwell_quant.research import deterministic_down
    from nunchaku import _C
    built = read(DEFAULT_LIBRARY.parent/'build.json')
    require(built['library_sha256']==sha(DEFAULT_LIBRARY) and built['grid_exp']==pilot.GRID_EXP and
            built['wheel_sha256']==sha(Path(_C.__file__)) and built['source_sha256']==sha(ROOT/'src/blackwell_quant/research/cuda/lattice_down.cu'),
            'Frozen SM120a library or original wheel changed')
    files=[Path(__file__),Path(inspect.getfile(compare)),Path(deploy.__file__),Path(gauge.__file__),
           Path(inspect.getfile(quantize_lattice_down)),Path(deterministic_down.__file__),Path(kv.__file__),
           ROOT/'src/blackwell_quant/runtime.py',ROOT/'src/blackwell_quant/native.py',DEFAULT_LIBRARY.parent/'build.json']
    source=read(kv.CONFIG)
    info=dict(protocol=sha(OUT/'protocol.json'),library=built['library_sha256'],source_config=sha(kv.CONFIG),
              native_model=source['state_fingerprint'],original_wheel=built['wheel_sha256'],
              deployment_source={str(p.resolve().relative_to(ROOT)):sha(p) for p in files},
              tf32=dict(matmul=False,cudnn=True),runtime=source['runtime_sha256'],
              measured_native_implementation=sha(kv.OUT/'implementation.json'),
              embeddings=[sha(ROOT/'artifacts/embeddings/pixart'/(encoder_cache_key(r)+'.pt')) for r in rows])
    require(source['resolution']==1024 and source['denoising_steps']==20 and
            all(sha(ROOT/'src/blackwell_quant'/k)==v for k,v in source['runtime_sha256'].items()) and
            spec['modes']==list(MODES),'Baseline PixArt runtime or settings changed')
    store(OUT/'implementation.json',info)


def probe_layers(deployment, spec, folder):
    from nunchaku.ops.quantize import svdq_quantize_w4a4_act_fuse_lora_cuda
    gauges=gauge.load_gauges()['layers']
    design=read(gauge.OUT/'design.json')
    diagnostics=read(gauge.OUT/'results.json')['layers']
    result={}
    for name in spec['probes']:
        core=deployment.cores[name]
        item=gauges[name]
        down=gauge.folded_words(core.proj_down,item,True).to('cuda')
        up=gauge.folded_words(core.proj_up,item,False).to('cuda')
        require(pilot.words(down.cpu())==item['folded']['down'] and pilot.words(up.cpu())==item['folded']['up'],
                'Hardware probe uses a different UP/DOWN scale basis')
        x,receipt=pilot.captured(name,item['inputs'],design,'heldout')
        require(receipt['selected_words_sha256']==diagnostics[name]['heldout_selected_sha256'],
                'Hardware probe tokens differ from CPU replay')
        x=torch.from_numpy(x).to(device=down.device,dtype=torch.bfloat16)
        def ordinary(v):
            return svdq_quantize_w4a4_act_fuse_lora_cuda(v,lora_down=down,smooth=core.smooth_factor,fp4=True)
        def enact(v,lattice):
            return quantize_lattice_down(v,down,core.smooth_factor,lattice=lattice,matched_up=up,library=DEFAULT_LIBRARY)
        try:
            result[name]=compare(x,ordinary,lambda v:enact(v,False),lambda v:enact(v,True))
        except (ValueError, RuntimeError) as error:
            raise ValueError(f'Native tile oracle failed at {name}: {error}') from error
        store(folder/'tiles'/(name+'.json'), result[name])
    return result


def kernel_counts(names):
    freq=Counter(names)
    def count(s):
        return sum(n for k,n in freq.items() if s in k)
    measured=dict(lattice=count('bw_rank32_lattice'),plain=count('bw_rank32_plain'),
                  ordinary_down=count('quantize_w4a4_fuse_lora_kernel'),fixed=sum(n for k,n in freq.items() if k=='_project' or k.startswith('_project_kernel')),
                  fp4=count('gemm_w4a4_fp4_kernel'),int4=count('gemm_w4a4_kernel'))
    require(measured==dict(lattice=252,plain=0,ordinary_down=28,fixed=28,fp4=280,int4=0),
            f'Unexpected native GPU events in one hybrid denoiser call: {measured}')
    return dict(counts=measured,kernels={k:n for k,n in freq.items()
                    if any(s in k for s in ('bw_rank32','w4a4','_project'))})


def trace_one(d,row,folder):
    from torch.profiler import profile,ProfilerActivity
    state=dict(step=0,active=False)
    session=profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA])
    def begin(*_):
        state['step']+=1
        if state['step']==10:
            torch.cuda.synchronize()
            session.start()
            state['active']=True
    def end(*_):
        if state['active']:
            torch.cuda.synchronize()
            session.stop()
            state['active']=False
    hooks=[d.native.transformer.register_forward_pre_hook(begin),d.native.transformer.register_forward_hook(end)]
    try:
        d.activate('hybrid')
        d.image('hybrid',row)
    finally:
        if state['active']:
            session.stop()
        for h in hooks: h.remove()
    require(state['step']==20,'Expected a full 20-step trace image')
    names=[e.name for e in session.events() if e.device_type==torch.autograd.DeviceType.CUDA]
    store(folder/'trace_events.json',dict(Counter(names)))
    return kernel_counts(names)


def identity():
    # PID and boot-relative process birth ticks identify an independent process across retries.
    proc=Path('/proc/self/stat').read_text().split(') ',1)[1].split()
    return dict(pid=os.getpid(),start_ticks=proc[19],boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip())


def images(folder,d,rows,pass_name):
    proofs=[]
    for i,r in enumerate(rows[8:]):
        order=list(MODES[i%3:]+MODES[:i%3])
        if pass_name=='b':
            order.reverse()
        record=dict(id=r['id'],seed=r['seed'],order=order,pngs={})
        for a in order:
            d.activate(a)
            im=d.image(a,r)
            require(im.mode=='RGB' and im.size==(1024,1024),'Wrong decoded image')
            path=folder/(r['filename']+'-'+a+'.png')
            atomic_save_png(im,path)
            record['pngs'][a]=dict(file=str(path.relative_to(ROOT)),sha256=sha(path),
                                   rgb=hashlib.sha256(im.tobytes()).hexdigest())
        proofs.append(record)
    return proofs


def session(rows,spec,stage):
    from pixart_lattice_deployment import Deployment
    require(torch.cuda.get_device_name()==spec['device'] and torch.cuda.get_device_capability()==(12,0),'Require RTX 5090')
    exclusive()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    run=sha(OUT/'implementation.json')
    process=identity()
    if stage=='b':
        require(read(OUT/'a.json')['process']!=process,'Session B needs a new process')
    receipt=OUT/(stage+'.json')
    if receipt.exists():
        return
    token=uuid4().hex
    folder=OUT/'attempts'/token
    folder.mkdir(parents=True)
    d=Deployment()
    try:
        diagnostic={}
        if stage=='a':
            diagnostic=dict(tiles=probe_layers(d,spec,folder),trace=trace_one(d,rows[8],folder),
                            trace_sha256=sha(folder/'trace_events.json'))
        renders=images(folder,d,rows,stage)
        timing=None
        if stage=='b':
            kv.benchmark(folder,d,rows,list(MODES),run)
            timing=dict(file=str((folder/'latency.json').relative_to(ROOT)),sha256=sha(folder/'latency.json'))
    finally:
        d.restore()
    store(receipt,dict(stage=stage,run=run,process=process,attempt=token,images=renders,
                       **diagnostic,timing=timing,layout=d.validation))


def verify(rows,spec):
    run=sha(OUT/'implementation.json')
    sessions=[read(OUT/(s+'.json')) for s in ATTEMPTS]
    a,b=sessions
    require(a['process']!=b['process'] and a['attempt']!=b['attempt'] and a['timing'] is None and
            set(a['tiles'])==set(spec['probes']) and kernel_counts([k for k,n in a['trace']['kernels'].items() for _ in range(n)])
            ==a['trace'] and all(v['repeats']==8 for v in a['tiles'].values()),'Missing authenticated hardware probe or separate executions')
    first=OUT/'attempts'/a['attempt']
    raw=read(first/'trace_events.json')
    require(sha(first/'trace_events.json')==a['trace_sha256'] and
            kernel_counts([k for k,n in raw.items() for _ in range(n)])==a['trace']
            and all(read(first/'tiles'/(k+'.json'))==v for k,v in a['tiles'].items()),'Changed raw hardware evidence')
    for name,saved in zip(ATTEMPTS,sessions,strict=True):
        require(saved['run']==run and saved['stage']==name and len(saved['images'])==8,'Incomplete session')
        folder=OUT/'attempts'/saved['attempt']
        for i,(row,r) in enumerate(zip(saved['images'],rows[8:],strict=True)):
            order=list(MODES[i%3:]+MODES[:i%3])
            require(row['id']==r['id'] and row['seed']==r['seed'] and set(row['pngs'])==set(MODES)
                    and row['order']==(order if name=='a' else order[::-1]),'Wrong paired row, seed or order')
            for m,v in row['pngs'].items():
                p=ROOT/v['file']
                require(p==folder/(r['filename']+'-'+m+'.png') and sha(p)==v['sha256'],'Changed smoke image')
                with Image.open(p) as im:
                    require(im.mode=='RGB' and im.size==(1024,1024) and hashlib.sha256(im.tobytes()).hexdigest()==v['rgb'],
                            'Wrong decoded smoke pixels')
    clock=ROOT/b['timing']['file']
    require(clock==OUT/'attempts'/b['attempt']/'latency.json' and sha(clock)==b['timing']['sha256'],'Changed clock')
    timing=read(clock)
    kv.validate_timing(timing,list(MODES),rows,run,kv.timing_order(rows,list(MODES)))
    match={m:sum(x['pngs'][m]['rgb']==y['pngs'][m]['rgb'] for x,y in zip(a['images'],b['images'],strict=True)) for m in MODES}
    medians=timing['median_seconds']
    ratio=medians['hybrid']/medians['release']
    store(OUT/'completion.json',dict(status='measured',run=run,protocol_sha256=sha(OUT/'protocol.json'),new_fid_images=0,
         session_sha256={s:sha(OUT/(s+'.json')) for s in ATTEMPTS},paired_image_count=8,cross_process_pixel_matches=match,
         layers=280,snapped=252,fixed=28,kernel_counts=a['trace']['counts'],median_seconds=medians,hybrid_release_ratio=ratio,
         timing_sha256=sha(clock),advance=match['hybrid']==8 and ratio<=1.05))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','a','b','verify'))
    stage=cli.parse_args().stage
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows,spec=prepare()
        binding(rows,spec)
        if stage in ATTEMPTS:
            session(rows,spec,stage)
        elif stage=='verify':
            verify(rows,spec)
