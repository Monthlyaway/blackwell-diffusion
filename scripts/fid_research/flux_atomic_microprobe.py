"""Probe standalone and fused FF rank32 reductions on captured FLUX.1-schnell inputs."""
import argparse
from importlib.metadata import distribution
from pathlib import Path
from statistics import median
import time

import numpy as np
import torch

from benchmark_frozen_runs import exclusive
from blackwell_quant.artifacts import load_state
from blackwell_quant.native import build_native
from blackwell_quant.research import deterministic_down as fixed
from blackwell_quant.research import lattice_down as fused
import flux_atomic_feasibility as cpu
from pixart_lattice_tile_oracle import bits_identical,compare as oracle,words_sha
from verify_flux_prompt_gain import read,digest,require

OUT=cpu.OUT
FC1='transformer_blocks.0.ff.net.0.proj'
FC2='transformer_blocks.0.ff.net.2'
MODES=['release','fixed','lattice']
POSITIONS=[0,3,12,23,34,45,54,63]


def protocol():
    plan=read(OUT/'protocol.json')
    evidence=read(OUT/'cpu.json')
    require(evidence['protocol']==digest(OUT/'protocol.json') and {cpu.PROBE,FC1,FC2} <= set(evidence['layers']),
            'Missing physical CPU reference')
    dist=distribution('nunchaku')
    for p,h in plan['wheel'].items():
        require(digest(Path(dist.locate_file(p)))==h,'Changed installed Nunchaku component '+p)
    require(all(digest(cpu.ROOT/p)==h for p,h in plan['sources'].items()),'CPU feasibility study sources changed')
    binary=fused.DEFAULT_LIBRARY
    require(digest(binary)==read(binary.parent/'build.json')['library_sha256'],'Changed SM120 standalone binary')
    paths=[Path(__file__),Path(fixed.__file__),Path(fused.__file__),Path(oracle.__code__.co_filename),
           binary,binary.parent/'build.json',OUT/'cpu.json',OUT/'protocol.json']
    plan=dict(sources={cpu.rel(p):digest(p) for p in paths},
              standalone='First dual image QKV, 256 real BF16 tokens from the eight diagnostic prompts. '
                'Build its ordinary core from the actual SVD32 compact checkpoint with the deployment converter. '
                'Check packed weights, fixed lookup, FP4 code/scale equality and the lattice buffer against genuine '
                'one-tile masked native MMA outputs. Check repeated fixed/lattice complete pre-norm QKV GEMM.',
              fused='First dual image FF1+FF2; keep FC1 quantized inputs and original-rank hidden fixed. '
                'Compare original fused upstream GEMM to requesting its explicit BF16 GELU output and suppressing '
                'its next-layer rank-down. Keep its native qout and E4M3 scales, replace only FC2 rank buffer via '
                'fixed-order Triton, then use original native FC2 GEMM. Record repeated outputs and equivalence. '
                'This is one materializing fallback test, not a custom fused lattice GEMM epilogue.',
              repeats=8,timing='3 warmups, 10 measured rotated calls per mode, synchronized single-stream wall time. '
                'QKV covers its rank-down plus FP4 GEMM before normalization, with endpoint weights installed outside '
                'timing. FF covers the FC1 GEMM/epilogue and full FC2 GEMM with FC1 quantizer outputs reused/invariant.',
              sampling=POSITIONS,scope='Microbenchmarks on 256 captured tokens; no token sequence attention, '
                    'full transformer, image generation, FID, or end-to-end latency.')
    cpu.save(OUT/'hardware_protocol.json',plan)
    return evidence


def materialize(name,evidence,states,manifests):
    from deepcompressor.backend.nunchaku.utils import NunchakuWeightPacker
    region=cpu.STATES.parent/'activations'/(name+'.pt')
    proof=evidence['layers'][name]
    require(digest(cpu.STATES/(name+'.pt'))==states[name+'.pt']['sha256']==proof['state'],'Changed physical state')
    s=load_state(cpu.STATES/(name+'.pt'))
    cap=cpu.tile.load(region)
    args={k:s[k].to('cuda') for k in ('residual','down','up','smooth','scales','global_scale')}
    args['residual']=args['residual'].to(torch.bfloat16)
    bias=cap['bias'].to('cuda') if cap['bias'] is not None else None
    core=build_native(**args,bias=bias).native
    for k,t in [('down',core.proj_down),('up',core.proj_up),('smooth',core.smooth_factor)]:
        require(words_sha(t)==proof['original_packed'][k], 'Live converter disagrees with CPU packed '+name+'/'+k)
    _,hold=cpu.capture(name,'heldout',manifests)
    require(hold==proof['heldout'],'Wrong held-out trajectory')
    dense_capture=cpu.tile.load(cpu.ROOT/hold['path'])['x']
    x=dense_capture.reshape(8,4,64,core.in_features)[:,:,POSITIONS].reshape(-1,core.in_features).contiguous()
    packer=NunchakuWeightPacker(4)
    dense=packer.unpack_lowrank_weight(core.proj_down.detach(),down=True).T.contiguous()
    return core,x.to('cuda'),dense


def distance(a,b):
    x,y=a.float(),b.float()
    require(a.shape==b.shape and torch.isfinite(x).all().item() and torch.isfinite(y).all().item(),'Nonfinite projection')
    diff=x.double()-y.double()
    return dict(exact=bits_identical(a,b),changed=int((a!=b).sum().item()),
                max_abs=float(diff.abs().max().item()),relative_l2=float((diff.norm()/y.double().norm().clamp_min(1e-30)).item()))


def clock_runs(keys,activate,call):
    samples={k:[] for k in keys}
    for i in range(13):
        for k in keys[i%len(keys):]+keys[:i%len(keys)]:
            activate(k)
            torch.cuda.synchronize()
            start=time.perf_counter()
            output=call(k)
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
            del output
            if i>=3:
                samples[k].append(elapsed)
    return dict(samples_seconds=samples,median_us={k:median(v)*1e6 for k,v in samples.items()})


def qkv(core,x,dense,gauge,lut):
    from deepcompressor.backend.nunchaku.utils import NunchakuWeightPacker
    packer=NunchakuWeightPacker(4)
    original={k:getattr(core,'proj_'+k).clone() for k in ('down','up')}
    folded={}
    for k,p in original.items():
        down=k=='down'
        logical=packer.unpack_lowrank_weight(p.cpu(),down=down)
        exponents=np.array(gauge['exponents'],dtype=np.int32)
        shifted=cpu.tile.fold(logical.float().numpy(),exponents[:,None] if down else -exponents[None,:])
        folded[k]=packer.pack_lowrank_weight(torch.from_numpy(shifted).bfloat16(),down=down).to('cuda')

    def activate(mode):
        weights=folded if mode=='lattice' else original
        for k,p in weights.items():
            getattr(core,'proj_'+k).copy_(p)

    def quant(mode,y):
        if mode=='lattice':
            return fused.quantize_lattice_down(y,core.proj_down,core.smooth_factor,lattice=True,matched_up=core.proj_up)
        q,s,h=core.quantize(y)
        if mode=='fixed':
            fixed.packed_projection(y,dense,lut,h)
        return q,s,h

    def call(mode):
        return core.forward_quant(*quant(mode,x))

    activate('lattice')
    proof=oracle(x,core.quantize,
                lambda y:fused.quantize_lattice_down(y,core.proj_down,core.smooth_factor),
                lambda y:quant('lattice',y),repeats=8)
    obs={}
    for mode in MODES:
        activate(mode)
        qs=quant(mode,x)
        y=core.forward_quant(*qs)
        _q,_s,h=qs
        if mode=='lattice':
            # Unfold the rank basis before comparing FP32 intermediates to the release.
            hidden=fixed.unpack_hidden(h,lut)[:len(x)]*torch.exp2(-torch.tensor(gauge['exponents'],device=x.device).float())
        else:
            hidden=fixed.unpack_hidden(h,lut)[:len(x)]
        if mode=='release':
            q0,s0,hidden0,y0=_q,_s,hidden,y
        require(bits_identical(_q,q0) and bits_identical(_s,s0),'QKV activation FP4/E4M3 mismatch')
        samples=[]
        for _ in range(7):
            a,b,c=quant(mode,x)
            require(bits_identical(a,q0) and bits_identical(b,s0),'QKV repeat quantized bytes changed')
            z=core.forward_quant(a,b,c)
            samples.append(dict(hidden_words_changed=int((c.view(torch.int32)!=h.view(torch.int32)).sum().item()),
                                output_bf16_changed=int((z!=y).sum().item())))
        obs[mode]=dict(hidden_vs_release=distance(hidden,hidden0),output_vs_release=distance(y,y0),
                       repeats=samples,output_sha=words_sha(y))
    times=clock_runs(MODES,activate,call)
    activate('release')
    return dict(tile_oracle=proof,modes=obs,timing=times,rows=len(x),input=words_sha(x),
                repeated_exact={k:all(all(n==0 for n in r.values()) for r in v['repeats']) for k,v in obs.items()})


def gelu(first,last,x,dense_first,dense_last,lut):
    from nunchaku.ops.gemm import svdq_gemm_w4a4_cuda
    q,s,h=first.quantize(x)
    fixed.packed_projection(x,dense_first,lut,h)
    m,n=len(x),first.out_features
    require(m==256 and n==last.in_features,'Fused microprobe expects one full M tile')

    def intermediate(mode):
        quantized=torch.empty((m,n//2),dtype=torch.uint8,device=x.device)
        scale=torch.empty((n//16,m),dtype=torch.float8_e4m3fn,device=x.device)
        hidden=torch.empty((m,32),dtype=torch.float32,device=x.device)
        activation=torch.empty((m,n),dtype=x.dtype,device=x.device) if mode=='materialized_fixed' else None
        native_down=mode=='fused_release'
        svdq_gemm_w4a4_cuda(act=q,wgt=first.qweight,out=activation,qout=quantized,ascales=s,wscales=first.wscales,
               oscales=scale,lora_act_in=h,lora_up=first.proj_up,lora_down=last.proj_down if native_down else None,
               lora_act_out=hidden if native_down else None,bias=first.bias,smooth_factor=last.smooth_factor,
               fp4=True,alpha=first.wtscale,wcscales=first.wcscales)
        if activation is not None:
            fixed.packed_projection(activation,dense_last,lut,hidden)
        return quantized,scale,hidden,activation

    def call(mode):
        return last.forward_quant(*intermediate(mode)[:3])

    results={}
    for mode in ('fused_release','materialized_fixed'):
        packed,scales,hidden,activation=intermediate(mode)
        y=last.forward_quant(packed,scales,hidden)
        if mode=='fused_release':
            base=(packed,scales,hidden,y)
        cross=[bits_identical(packed,base[0]),bits_identical(scales,base[1])]
        repeats=[]
        for _ in range(7):
            a,b,c,z=intermediate(mode)
            out=last.forward_quant(a,b,c)
            repeats.append(dict(codes_identical=bits_identical(a,packed),scales_identical=bits_identical(b,scales),
                     changed_fp32=int((c.view(torch.int32)!=hidden.view(torch.int32)).sum().item()),
                     changed_output_bf16=int((out!=y).sum().item())))
        data=dict(codes_and_scales_vs_fused=cross,hidden_vs_fused=distance(hidden,base[2]),output_vs_fused=distance(y,base[3]),
                  repeats=repeats,output_sha=words_sha(y))
        if activation is not None:
            native_q,native_s,native_h=last.quantize(activation)
            data['materialized_vs_standalone']=dict(packed_equal=bits_identical(native_q,packed),
                 scale_equal=bits_identical(native_s,scales),fixed_vs_native_hidden=distance(hidden,native_h))
        results[mode]=data
    times=clock_runs(list(results),lambda _:None,call)
    r=results['materialized_fixed']
    feasible=all(r['codes_and_scales_vs_fused']) and all(
            z['codes_identical'] and z['scales_identical'] and z['changed_fp32']==z['changed_output_bf16']==0 for z in r['repeats'])
    return dict(modes=results,timing=times,input=words_sha(x),fc1_input_fixed_sha=words_sha(h),
                matched_codes_scales_and_repeatable=feasible)


@torch.inference_mode()
def run():
    evidence=protocol()
    if (OUT/'hardware.json').exists():
        require(read(OUT/'hardware.json')['protocol']==digest(OUT/'hardware_protocol.json'), 'Changed hardware protocol')
        return
    exclusive()
    require(torch.cuda.get_device_capability()==(12,0) and '5090' in torch.cuda.get_device_name(),
            'Expected dedicated SM120 RTX 5090')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    states,manifests=cpu.verify_sources()
    lut,layout=fixed.validate_layout('cuda')
    require(layout['analytic_offsets_equal_empirical'],'Unexpected packed rank layout')
    core,x,down=materialize(cpu.PROBE,evidence,states,manifests)
    attention=qkv(core,x,down,evidence['layers'][cpu.PROBE],lut)
    del core,x,down
    first,x,df=materialize(FC1,evidence,states,manifests)
    last,_,dl=materialize(FC2,evidence,states,manifests)
    mlp=gelu(first,last,x,df,dl,lut)
    cpu.save(OUT/'hardware.json',dict(protocol=digest(OUT/'hardware_protocol.json'),layout=layout,qkv=attention,
             gelu=mlp,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,
             scoped_pass=attention['repeated_exact']['lattice'] and attention['repeated_exact']['fixed']
                         and mlp['matched_codes_scales_and_repeatable']))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('register','run'))
    if cli.parse_args().stage=='register':
        protocol()
    else:
        run()
