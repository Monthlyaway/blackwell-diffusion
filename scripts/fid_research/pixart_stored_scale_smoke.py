"""Check packed hardware output against an independent logical group-16 encoder on RTX 5090."""
import argparse
from collections import Counter
import fcntl
import inspect
from pathlib import Path
from uuid import uuid4

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from benchmark_frozen_runs import exclusive
from blackwell_quant.native import unpack_native_activation
from blackwell_quant.research.scope_control import install_scope
from blackwell_quant.runtime import encoder_cache_key, generate_one, load_pipeline
import pixart_kv_fid_search as kv
from pixart_lattice_tile_oracle import bits_identical, words_sha
import pixart_rank32_atomic_lattice as archive
from run_experiments import state_fingerprint

ROOT, sha, read, require = archive.ROOT, archive.sha, archive.read, archive.require
OUT = ROOT / 'results/pixart/stored_scale_smoke_v1'
ACT = ROOT / 'results/pixart/rank32_atomic_lattice_full_v1'
MECHANISM = ROOT / 'results/pixart/activation_scale_recode_v1'
STATE = archive.CAL / 'svd_iter_r32'
META = kv.CONFIG.with_name('layer_metadata.json')
MODES = ('wheel', 'plain', 'recode')
PROBES = ('transformer_blocks.0.attn1.to_q', 'transformer_blocks.0.attn2.to_q',
          'transformer_blocks.13.ff.net.0.proj', 'transformer_blocks.27.ff.net.2')
MID = (.25, .75, 1.25, 1.75, 2.5, 3.5, 5.)
LEVELS = (0., .5, 1., 1.5, 2., 3., 4., 6.)


def save(path, value):
    kv.record(path, value, immutable=True)


@triton.jit
def _smoothed(X, S, Y, N: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X+i, mask=i<N, other=0.).to(tl.float32)
    s = tl.load(S+i%K).to(tl.float32)
    # The source epilogue adds +0 in BF16 before __fdividef. Canonicalize -0.
    x = tl.where(x == 0, 0., x)
    y = libdevice.fast_dividef(x,s).to(tl.bfloat16)
    tl.store(Y+i,y,mask=i<N)


@triton.jit
def _rcp(X, R, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X+i, mask=i<N, other=1.).to(tl.float32)
    r = tl.inline_asm_elementwise('rcp.approx.ftz.f32 $0, $1;', constraints='=f,f', args=[x],
                                  dtype=tl.float32,is_pure=True,pack=1)
    tl.store(R+i,r,mask=i<N)


def rcp(scale):
    require(scale.is_contiguous() and scale.dtype==torch.float32 and scale.is_cuda,'Invalid reciprocal input')
    output = torch.empty_like(scale)
    _rcp[(triton.cdiv(scale.numel(),256),)](scale,output,scale.numel(),256)
    return output


def e2m1(x, scale=1.):
    """Compare in the original units. All E4M3 products with a midpoint are exactly representable."""
    a = x.abs()
    code = torch.zeros_like(a, dtype=torch.int32)
    for i,mid in enumerate(MID):
        cut = scale * mid
        code += (a >= cut) if i%2 else (a > cut)
    return torch.copysign(x.new_tensor(LEVELS)[code.long()], x)


def exact_recode(values, stored):
    s = stored.unsqueeze(-1)
    return torch.where(s == 0, 0., e2m1(values, s))


def coverage(values, stored, stock):
    peak = values.abs().amax(-1)
    # Compare rational 6*x/min(peak,2688) to the midpoint without dividing or
    # rounding 1/6. FP64 represents every product below exactly for BF16 inputs.
    numerator = values.double() * 6.
    bound = peak.double().clamp_max(2688.).unsqueeze(-1)
    original_ideal = e2m1(numerator,bound)
    diff = (stock != original_ideal) & (bound > 0)
    stored_mid = torch.zeros_like(values, dtype=torch.bool)
    stock_mid = torch.zeros_like(values, dtype=torch.bool)
    for mid in MID:
        stored_mid |= values.abs() == stored.unsqueeze(-1)*mid
        stock_mid |= numerator.abs() == bound*mid
    require(not bool((diff & ~stock_mid).any()), 'Original encoder diverges from an exact non-tie')
    return dict(elements=values.numel(), groups=peak.numel(), zero_input_groups=int((peak==0).sum()),
                underflow_groups=int(((peak>0)&(stored==0)).sum()), overflow_groups=int((peak>2688.).sum()),
                ideal_midpoints=int((stored_mid & (stored.unsqueeze(-1)>0)).sum()),
                above_max_elements=int(((values.abs()>6*stored.unsqueeze(-1)) & (stored.unsqueeze(-1)>0)).sum()),
                stock_ties_differing_from_exact=int(diff.sum()))


def reference(x, smooth):
    require(x.is_cuda and x.dtype==torch.bfloat16 and x.ndim==2 and x.is_contiguous() and x.shape[1]%128==0 and
            smooth.dtype==torch.bfloat16 and smooth.device==x.device and smooth.shape==(x.shape[1],) and smooth.is_contiguous() and bool((smooth>0).all()) and
            bool(torch.isfinite(x).all()) and bool(torch.isfinite(smooth).all()), 'Invalid logical smoothing inputs')
    y = torch.empty_like(x)
    _smoothed[(triton.cdiv(x.numel(),256),)](x,smooth,y,x.numel(),x.shape[1],256)
    values = y.float().reshape(len(x),-1,16)
    require(bool(torch.isfinite(values).all()), 'Nonfinite result after native BF16 smoothing')
    raw = (values.abs().amax(-1) * (1./6)).clamp_max(448.)
    stored = raw.to(torch.float8_e4m3fn).float()
    recoded = exact_recode(values,stored)
    stock = e2m1(values * rcp(raw)[...,None])
    return values, raw, stored, stock, recoded


def check_buffers(x, smooth, outputs):
    wheel, plain, recode = [outputs[a] for a in MODES]
    require(bits_identical(wheel[0],plain[0]) and bits_identical(wheel[1],plain[1]) and
            bits_identical(wheel[1],recode[1]), 'Wheel/plain codes or E4M3 scale bytes changed')
    native, scales = unpack_native_activation(wheel[0],wheel[1])
    actual, _ = unpack_native_activation(recode[0],recode[1])
    n = len(x)
    values, raw, expected_scale, expected_stock, expected_recode = reference(x,smooth)
    require(bits_identical(scales[:n],expected_scale.to(scales.dtype)) and (scales[n:].float()==0).all(),
            'Actual packed E4M3 values differ from raw group maxima')
    old = native[:n].reshape_as(values)
    out = actual[:n].reshape_as(values)
    # On the release kernel amax=0 causes 0*inf for the E2M1 conversion. The
    # wheel/plain comparison above checks these bytes as well; assign no mathematical code to NaN.
    valid = (raw>0).unsqueeze(-1).expand_as(values)
    require(bits_identical(old[valid],expected_stock[valid]), 'Original FP4 codes disagree with unrounded-scale oracle')
    require(bits_identical(out,expected_recode) and (actual[n:].view(torch.int32)==0).all(),
            'Stored-scale FP4 bits disagree with oracle or padded +0')
    result = coverage(values, expected_scale, old)
    return dict(**result, changed_real_code_bits=int((old.view(torch.int32)!=out.view(torch.int32)).sum()),
                changed_value_levels=int((old!=out).sum()), stock_defined_elements=int(valid.sum()),
                padded_rows=len(scales)-n, stock_q_sha256=words_sha(wheel[0]), recode_q_sha256=words_sha(recode[0]),
                scale_sha256=words_sha(wheel[1]), recode_oracle_sha256=words_sha(expected_recode))


def fixture(k):
    """Unit smoothing makes every midpoint and its adjacent BF16 words exactly reproducible."""
    require(k%128==0 and k>=128,'Expected a complete native input tile')
    levels = torch.tensor(MID,dtype=torch.bfloat16)
    below = torch.nextafter(levels,torch.zeros_like(levels))
    above = torch.nextafter(levels,torch.full_like(levels,8.))
    x = torch.zeros(11,k,dtype=torch.bfloat16)
    g = x.view(len(x),-1,16)
    for i,v in enumerate([below,levels,above,-below,-levels,-above]):
        g[i,:,0] = 6
        g[i,:,1:8] = v
    # Scale 1.875 has a float32 reciprocal product just above the exact 5.0 tie;
    # the legal nearest-even result is +4 for 9.375 / 1.875, and -4 for its negative.
    g[9,:,0] = g[10,:,0] = 11.25
    g[9,:,1:8] = levels * 1.875
    g[10,:,1:8] = levels * -1.875
    g[6,:,0:2] = torch.tensor([1./512,-1./512])  # (amax / 6) rounds to stored zero.
    g[7,:,0:2] = torch.tensor([4096.,-4096.])     # Highest E4M3 microscale and saturated E2M1.
    return x


def measure_layer(x, smooth, mode_calls):
    outputs = {a:mode_calls[a](x) for a in MODES}
    facts = check_buffers(x,smooth,outputs)
    hidden = outputs['wheel'][2].double()
    require(float(hidden.norm())>0 and bool(torch.isfinite(hidden).all()),'Empty native rank signal')
    repeats = []
    for a in MODES:
        other = mode_calls[a](x)
        require(all(bits_identical(other[i],outputs[a][i]) for i in (0,1)), 'Quantized bytes changed on repeat')
        rel = float((hidden-outputs[a][2].double()).norm()/hidden.norm())
        require(rel<=1e-5, f'Unexpected FP32 rank discrepancy in {a}')
        repeats.append(dict(mode=a,relative_l2_to_wheel=rel,changed_repeat_words=int(
            (outputs[a][2].view(torch.int32)!=other[2].view(torch.int32)).sum())))
    # In a single 128-wide nonzero K tile, scheduling cannot change the sum.
    tiles = sorted({0,x.shape[1]//256,x.shape[1]//128-1})
    single = []
    for tile in tiles:
        masked = torch.zeros_like(x)
        masked[:,128*tile:128*(tile+1)] = x[:,128*tile:128*(tile+1)]
        rank = [mode_calls[a](masked)[2] for a in MODES]
        require(bool(rank[0].abs().max()>0) and all(bits_identical(rank[0],r) for r in rank[1:]),
                'Single-tile rank DOWN output changed')
        single.append(dict(tile=tile,hidden_sha256=words_sha(rank[0])))
    return dict(**facts,repeats=repeats,single_tiles=single)


def register():
    meta = read(META)
    scope = read(ACT/'design.json')
    row_map = {r['id']:r for r in read(ROOT/'artifacts/data/calibration.json')}
    rows = [row_map[k] for k in (scope['ids']['train']+scope['ids']['heldout'])[:13]]
    names = sorted(read(MECHANISM/'design.json')['layers'])
    require(len(names)==224 and len(meta)==280 and set(PROBES)<=set(names) and len(rows)==13,
            'Wrong PixArt image-token sites or timing cohort')
    spec = dict(model='PixArt-Σ',steps=20,resolution=1024,guidance=4.5,batch=1,hardware='NVIDIA GeForce RTX 5090',
                modes=list(MODES), sites=names, probes=list(PROBES), timing_ids=[[r['id'],r['seed']] for r in rows],
                inputs=dict(native=sha(kv.CONFIG),layers=sha(META),native_state=read(kv.CONFIG)['state_fingerprint'],
                            archive=sha(ACT/'design.json'),audit=sha(ACT/'results.json'),
                            mechanism_design=sha(MECHANISM/'design.json'),mechanism_selection=sha(MECHANISM/'selection.json')),
                encoder='Recode all 224 image-token projections for the wide candidate; the other 56 text K/V remain wheel. '
                        'All main GEMMs and all original packed weights stay in place.',
                oracle='640 measured BF16 inputs per site; ordinary logical group16 axis. Use CUDA libdevice __fdividef and BF16 '
                       'rounding for smoothing. Compute E4M3 rounding of clamped amax*(float32(1/6)) and independently compare '
                       'each BF16 value to exact E4M3 scale times the seven E2M1 boundaries. Verify every code including the '
                       'positive-zero policy for zero stored scale, signed zero on other scales and all padded values. Reproduce '
                       'stock normalization with PTX rcp.approx.ftz and bound stock errors against exact 6*x/min(amax,2688) '
                       'to true ties or zero groups. The synthetic fixture covers unit-scale ties, adjacent BF16 neighbours, '
                       'non-power-of-two microscale 1.875, underflow and saturation.',
                rank='One isolated nonzero K tile at first, middle, last on each site. Require identical FP32 rank words; '
                     'report same-input repeats on full K due to ordinary FP32 atomic ordering.',
                timing='One full profiled step for each mode. 3 warmups plus 10 synchronized complete ordinary images per mode, '
                       'same registered rows and shuffled within-row order. Switch modes outside the clock, no PNG write or image scorer.',
                gate='After all hardware checks, allocate direct image FID only if recode median <=1.05 times wheel.')
    save(OUT/'protocol.json',spec)
    return rows,spec


def binding(rows):
    from blackwell_quant.research import stored_scale
    from blackwell_quant.research import lattice_down
    from nunchaku import _C
    from nunchaku.models.linear import SVDQW4A4Linear
    lib = Path(stored_scale.DEFAULT_LIBRARY)
    build = read(lib.with_name('build.json'))
    require(build['library_sha256']==sha(lib) and build['wheel_sha256']==sha(Path(_C.__file__)), 'Different SM120 library or wheel')
    src = [Path(__file__),Path(stored_scale.__file__),Path(archive.__file__),Path(kv.__file__),Path(inspect.getfile(unpack_native_activation)),
           Path(inspect.getfile(install_scope)),Path(inspect.getfile(kv.validate_timing)),Path(inspect.getfile(kv.timing_order)),
           Path(inspect.getfile(generate_one)),Path(inspect.getfile(exclusive)),Path(inspect.getfile(bits_identical)),
           Path(inspect.getfile(state_fingerprint)),Path(lattice_down.__file__),lib.with_name('build.json')]
    plan = dict(protocol=sha(OUT/'protocol.json'),library_sha256=sha(lib),wheel_sha256=build['wheel_sha256'],
                library=str(lib.relative_to(ROOT)),code={str(p.resolve().relative_to(ROOT)):sha(p) for p in src},
                native_python_source=sha(Path(inspect.getfile(SVDQW4A4Linear))),
                torch=torch.__version__,triton=triton.__version__,generation_tf32=dict(matmul=False,cudnn=True),
                embeddings=[sha(ROOT/'artifacts/embeddings/pixart'/(encoder_cache_key(r)+'.pt')) for r in rows])
    save(OUT/'implementation.json',plan)


def trace_names(mode,names,sites):
    freq = Counter(names)
    def count(key):
        return sum(v for k,v in freq.items() if key in k)
    measured = dict(wheel=count('quantize_w4a4_fuse_lora_kernel'),plain=count('bw_scale_control'),
                    recode=count('bw_scale_recode'),fp4=count('gemm_w4a4_fp4_kernel'),int4=count('gemm_w4a4_kernel'))
    expected = dict(wheel=280 if mode=='wheel' else 280-sites,plain=sites if mode=='plain' else 0,
                    recode=sites if mode=='recode' else 0,fp4=280,int4=0)
    require(measured==expected, f'Unexpected {mode} kernels {measured}; expected {expected}')
    return measured


def profile_mode(dep,mode,row,folder,n):
    from torch.profiler import profile,ProfilerActivity
    profiler = profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA])
    call, active = 0, False
    def start(*args):
        nonlocal call, active
        call+=1
        if call==10:
            torch.cuda.synchronize()
            profiler.start()
            active=True
    def stop(*args):
        nonlocal active
        if active:
            torch.cuda.synchronize()
            profiler.stop()
            active=False
    dep.activate(mode)
    hooks = [dep.native.transformer.register_forward_pre_hook(start),dep.native.transformer.register_forward_hook(stop)]
    try:
        dep.image(mode,row)
    finally:
        if active:
            profiler.stop()
        for h in hooks:
            h.remove()
    require(call==20,'Unexpected PixArt denoiser schedule')
    source = [e.name for e in profiler.events() if e.device_type==torch.autograd.DeviceType.CUDA]
    save(folder/(mode+'-kernels.json'),dict(Counter(source)))
    return trace_names(mode,source,n)


class Deployment:
    def __init__(self,spec):
        from blackwell_quant.research.stored_scale import StoredScaleDeployment
        require(state_fingerprint(STATE)==spec['inputs']['native_state'],'Different original weights')
        self.native = load_pipeline('pixart')
        self.native.transformer.eval().requires_grad_(False)
        self.native.vae.eval().requires_grad_(False)
        metadata = install_scope(self.native.transformer,STATE,'pixart','all')
        require(metadata==read(META),'Released native layout changed')
        self.switch = StoredScaleDeployment(self.native.transformer,spec['sites'])
        self.current = None

    def activate(self,mode):
        self.switch.set_mode(mode)
        self.current = mode

    def image(self,mode,row):
        require(mode==self.current,'Activation mode changed during dispatch')
        return generate_one(self.native,'pixart',row,1024,20)

    def calls(self,layer):
        methods = {}
        for mode in MODES:
            self.activate(mode)
            methods[mode] = layer.native.quantize
        return methods


def gpu(rows,spec,run):
    exclusive()
    require(torch.cuda.get_device_name()==spec['hardware'] and torch.cuda.get_device_capability()==(12,0),'Require RTX 5090')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    folder=OUT/'attempts'/uuid4().hex
    folder.mkdir(parents=True)
    d=Deployment(spec)
    try:
        scope, recorded = read(ACT/'design.json'),read(ACT/'results.json')['layers']
        for name in PROBES:
            layer=d.native.transformer.get_submodule(name)
            x, receipt = archive.captured(name,layer.in_features,scope,'heldout')
            require(receipt['selected_words_sha256']==recorded[name]['heldout_selected_sha256'] and len(x)==640,
                    'Different heldout activations')
            real = torch.from_numpy(x).to('cuda',torch.bfloat16).contiguous()
            raw = measure_layer(real,layer.smooth,d.calls(layer))
            require(raw['changed_real_code_bits']>0,'Recoding had no effect in a registered probe')
            save(folder/(name+'.json'),dict(**raw,input=receipt))
        layer=d.native.transformer.get_submodule(PROBES[0])
        original = layer.native.smooth_factor.detach().clone()
        try:
            layer.native.smooth_factor.fill_(1.)
            x=fixture(layer.in_features).to('cuda')
            outputs={a:f(x) for a,f in d.calls(layer).items()}
            syn=check_buffers(x,torch.ones_like(layer.smooth),outputs)
        finally:
            layer.native.smooth_factor.copy_(original)
        require(bits_identical(layer.native.smooth_factor,original) and all(syn[k]>0 for k in
                ('ideal_midpoints','zero_input_groups','underflow_groups','overflow_groups','above_max_elements')),
                'Missing synthetic boundary or original smoothing restoration')
        save(folder/'fixture.json',syn)
        for mode in MODES:
            profile_mode(d,mode,rows[0],folder,len(spec['sites']))
        kv.benchmark(folder,d,rows,list(MODES),run)
    finally:
        d.switch.restore()
    paths=[*PROBES,'fixture','latency',*[m+'-kernels' for m in MODES]]
    save(OUT/'hardware.json',dict(run=run,attempt=folder.name,sha256={n:sha(folder/(n+'.json')) for n in paths}))


def verify(rows,spec,run):
    rec=read(OUT/'hardware.json')
    require(rec['run']==run and len(rec['attempt'])==32 and set(rec['attempt'])<=set('0123456789abcdef'),
            'Wrong hardware run')
    folder=OUT/'attempts'/rec['attempt']
    keys={*PROBES,'fixture','latency',*[a+'-kernels' for a in MODES]}
    require(set(rec['sha256'])==keys and all(sha(folder/(n+'.json'))==h for n,h in rec['sha256'].items()),
            'Hardware evidence changed')
    sums={}
    archive_layers=read(ACT/'results.json')['layers']
    for n in PROBES:
        v=read(folder/(n+'.json'))
        m,k = v['input']['shape']
        require(m==640 and k%128==0 and v['input']['selected_words_sha256']==archive_layers[n]['heldout_selected_sha256']
                and v['elements']==m*k==v['groups']*16 and v['padded_rows']==-m%256
                and 0<v['changed_real_code_bits']<=v['elements']
                and [t['tile'] for t in v['single_tiles']]==[0,k//256,k//128-1]
                and [r['mode'] for r in v['repeats']]==list(MODES)
                and all(0<=r['relative_l2_to_wheel']<=1e-5 and r['changed_repeat_words']>=0 for r in v['repeats']),
                'Invalid archived real-input evidence')
        sums[n]=v['changed_real_code_bits']
    fixture_proof=read(folder/'fixture.json')
    require(all(fixture_proof[k]>0 for k in ('ideal_midpoints','zero_input_groups','underflow_groups','overflow_groups',
            'above_max_elements')),'Missing encoder boundaries')
    trace={}
    for mode in MODES:
        raw=read(folder/(mode+'-kernels.json'))
        trace[mode]=trace_names(mode,list(Counter(raw).elements()),len(spec['sites']))
    timing=read(folder/'latency.json')
    kv.validate_timing(timing,list(MODES),rows,run,kv.timing_order(rows,list(MODES)))
    med=timing['median_seconds']
    ratio=med['recode']/med['wheel']
    result=dict(status='measured',run=run,protocol_sha256=sha(OUT/'protocol.json'),hardware_sha256=sha(OUT/'hardware.json'),
                sites=len(spec['sites']),kernel_counts=trace,changed_code_words=sums,median_seconds=med,
                recode_over_wheel=ratio,advance=ratio<=1.05,new_fid_images=0)
    save(OUT/'completion.json',result)
    return result


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('register','prepare','gpu','verify'))
    stage=cli.parse_args().stage
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.smoke.lock').open('a') as guard,torch.inference_mode():
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows,spec=register()
        if stage!='register':
            binding(rows)
            run=sha(OUT/'implementation.json')
            if stage=='gpu' and not (OUT/'hardware.json').exists():
                gpu(rows,spec,run)
            if stage in ('gpu','verify'):
                print(verify(rows,spec,run))
