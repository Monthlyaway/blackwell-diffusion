"""Authenticate the original SVDQuant INT4 SANA file and inspect the SM120a wheel without using CUDA."""
from collections import Counter
from importlib.metadata import distribution
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from safetensors import safe_open
import torch

import sana_official_int4_download as release
import verify_sana_public_nvfp4 as fp4
from search_gains import record
from search_fid_features import ROOT, digest

OUT=ROOT/'results/sana/official_int4_comparator_v1'
EXTENSION_SHA='ce1897045c89c91a598e6d8eed1be29015cd378768d39ae8436b1a5b063824bb'
WHEEL='1.0.2+torch2.7'
PARENT=ROOT/'results/sana/public_nvfp4_baseline_v1'


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def wheel():
    pkg=distribution('nunchaku')
    path,=[Path(pkg.locate_file(p)) for p in pkg.files if str(p).startswith('nunchaku/_C.') and str(p).endswith('.so')]
    require(pkg.version==WHEEL and digest(path)==EXTENSION_SHA,'Need the original released extension')
    return path


def check_instructions(assembly):
    require(assembly.count('Function :')==1 and 'EF_CUDA_SM120' in assembly and 'code for sm_120a' in assembly,
            'Wrong GPU binary or multiple functions')
    counts=Counter(m.group(1) for line in assembly.splitlines() if (m:=re.search(r'/\*[a-fA-F0-9]+\*/\s+(?:@[!\w]+\s+)?([\w.]+)\b',line)))
    mma={k:v for k,v in counts.items() if 'MMA' in k}
    require(any(k.startswith('IMMA.') for k in mma) and not any('TRAP' in k or k=='BPT.TRAP' for k in counts),
            'Missing integer MMA instructions or a trapping kernel body')
    return dict(mma=mma,n_instructions=sum(counts.values()),exit_count=counts['EXIT'])


def binary():
    ext=wheel()
    tool=ext.parent.parent/'triton/backends/nvidia/bin/cuobjdump'
    version=subprocess.check_output([tool,'--version'],text=True)
    require('V12.8' in version,'Unexpected cuobjdump version')
    with TemporaryDirectory() as tmp:
        subprocess.run([tool,'-xelf','sm_120a',ext],cwd=tmp,check=True,stdout=subprocess.DEVNULL)
        groups=[]
        for cubin in sorted(Path(tmp).glob('*.cubin')):
            symbols=[line.split()[-1] for line in subprocess.check_output(['nm','-S','--defined-only',cubin],text=True).splitlines()
                     if 'invoke_kernel' in line and 'GEMMConfig_W4A4ILb1ELb0E' in line and 'gemm_w4a4_kernel' in line]
            if any('EpilogueLiteLA' in s for s in symbols):
                groups.append((cubin,symbols))
        require(len(groups)==1,'Need exactly one BF16 + INT4 LiteLA compilation unit')
        cubin,symbols=groups[0]
        evidence=[]
        for litela in (False,True):
            candidates=sorted(s for s in symbols if ('EpilogueLiteLA' in s)==litela)
            symbol=candidates[0]
            asm=subprocess.check_output([tool,'-sass','-fun',symbol,cubin],text=True)
            evidence.append(dict(litela=litela,available_specializations=len(candidates),representative=symbol,
                                 **check_instructions(asm)))
        chosen=dict(name=cubin.name,sha256=digest(cubin),total_int4_gemm_symbols=len(symbols),samples=evidence)
    return dict(package_version=WHEEL,extension_sha256=EXTENSION_SHA,sm120a=chosen,cuobjdump_sha256=digest(tool),
                cuobjdump_version=version.strip(),loader_sha256={p:digest(ext.parent/p) for p in [
                'utils.py','models/transformers/transformer_sana.py','models/transformers/utils.py']})


def signature():
    sig=fp4.signature_table()
    for group,(n,k) in fp4.PROJECTIONS.items():
        del sig[group+'.wcscales']
        sig[group+'.wscales']=('BF16',[k//64,n])
    return sig


def weights():
    for name in release.FILES:
        release.verify(release.DIRECTORY/name,name)
    path=release.DIRECTORY/release.WEIGHT
    require(digest(fp4.LOCAL_MODEL)==json.loads((PARENT/'weights.json').read_text())['local_reference']['weights_sha256'],
            'Different local BF16 source')
    with (safe_open(path,framework='pt',device='cpu') as x,
          safe_open(fp4.LOCAL_MODEL,framework='pt',device='cpu') as teacher,
          safe_open(fp4.MODELDIR/'unquantized_layers.safetensors',framework='pt',device='cpu') as nv_shell,
          safe_open(fp4.MODELDIR/'transformer_blocks.safetensors',framework='pt',device='cpu') as nv):
        meta=x.metadata()
        cfg=json.loads(meta['config'])
        require(meta['model_class']=='NunchakuSanaTransformer2DModel' and cfg==json.loads((fp4.MODELDIR/'config.json').read_text()),
                'These INT4 and NVFP4 release architectures differ')
        outer=[k for k in x.keys() if not k.startswith('transformer_blocks.')]
        require(len(outer)==16 and set(outer)==set(nv_shell.keys()),'Unexpected retained tensor set')
        shell={}
        for k in outer:
            a=x.get_tensor(k)
            t=teacher.get_tensor(k)
            require(a.dtype==torch.float32 and t.dtype==torch.bfloat16 and a.shape==t.shape,'Unexpected loader source tensors')
            shell[k]=dict(count=a.numel(),bf16_teacher_mismatches=int((a.bfloat16()!=t).sum()),
                          nvfp4_raw_mismatches=int((a!=nv_shell.get_tensor(k)).sum()))
        allkeys=set(outer)
        sig=signature()
        retained,patterns,stored_bias=[],np.zeros(16,dtype=np.int64),[]
        kv=[]
        for block in range(20):
            prefix=f'transformer_blocks.{block}.'
            for i,component in enumerate(('k','v')):
                values={}
                for kind in ('weight','bias'):
                    name=prefix+'cross_attn.kv_linear.'+kind
                    official=x.get_tensor(name).chunk(2)[i].float()
                    reference=teacher.get_tensor(prefix+'attn2.to_'+component+'.'+kind).float()
                    public=nv.get_tensor(name).chunk(2)[i].float()
                    values[kind]=dict(count=official.numel(),official_teacher_ne=int((official!=reference).sum()),
                                      nvfp4_teacher_ne=int((public!=reference).sum()))
                    if kind=='weight':
                        gain=(official*reference).sum(1)/reference.square().sum(1)
                        require(torch.isfinite(gain).all(),'Nonfinite channel gain')
                        values['channel_gain_range']=[float(gain.min()),float(gain.max())]
                        predicted=gain[:,None]*reference
                    else:
                        predicted=gain*reference
                    values[kind]['relative_residual_after_channel_gain']=float(
                        torch.linalg.vector_norm(official-predicted)/torch.linalg.vector_norm(official))
                kv.append(dict(block=block,projection=component,**values))
            for suffix,(dtype,shape) in sig.items():
                k=prefix+suffix
                allkeys.add(k)
                item=x.get_slice(k)
                require((item.get_dtype(),item.get_shape())==(dtype,shape),'Changed physical format at '+k)
                if suffix.endswith('.qweight'):
                    q=x.get_tensor(k).numpy().reshape(-1).view(np.uint8)
                    sample=q[np.linspace(0,len(q)-1,num=2048,dtype=int)]
                    patterns+=np.bincount(sample&15,minlength=16)+np.bincount(sample>>4,minlength=16)
                if suffix.endswith(('.weight','.bias')) or suffix=='scale_shift_table':
                    t=x.get_tensor(k)
                    retained.append(dict(name=k,count=t.numel(),different_from_nvfp4=int((t!=nv.get_tensor(k)).sum())))
                if suffix=='attn.out_proj.bias':
                    stored_bias.append(int(x.get_tensor(k).count_nonzero()))
        require(set(x.keys())==allkeys,'INT4 checkpoint includes unaccounted parameters')
    return dict(repo=release.REPO,revision=release.REV,files={k:dict(nbytes=n,sha256=s) for k,(n,s) in release.FILES.items()},
        base_transformer_sha256=digest(fp4.LOCAL_MODEL),config=cfg,outer=shell,retained=retained,bf16_kv=kv,stored_out_bias_nonzero=stored_bias,
        registered_packed_shapes={k:[dtype,shape] for k,(dtype,shape) in sig.items()},packed_code_sample=dict(bytes_per_group=2048,low_and_high_nibble_counts=patterns.tolist()),
        tensors=len(allkeys),blocks=20,packed_groups=140,active_packed_gemms_per_forward=120,active_quantized_logical=160,
        bf16_text_kv=40,low_rank=32,main_weight='signed INT4, two nibbles per I8, BF16 group-64 scales',
        activation='four-bit packed activations with BF16 group-64 scales, signed/unsigned specialization selected by the upstream GEMM',
        license='NVIDIA License linked from upstream model card')


def audit():
    torch.set_num_threads(2)
    data=dict(weights=weights(),wheel=binary(),source={p.name:digest(p) for p in
        [Path(__file__).resolve(),Path(release.__file__),Path(fp4.__file__)]})
    record(OUT/'audit.json',data,immutable=True)
    return data


if __name__=='__main__':
    audit()
