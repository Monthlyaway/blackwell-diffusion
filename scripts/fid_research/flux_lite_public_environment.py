"""Fetch checksum-pinned public assets, or inspect a separately installed runtime with CUDA hidden."""
import argparse
from hashlib import file_digest
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import struct
import sys
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/flux/nunchaku_lite_public_v1'
SOFTWARE = ROOT/'artifacts/software/nunchaku_lite_public_v1'


def digest(p):
    with p.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def read(p):
    return json.loads(p.read_text())


def require(x,m):
    if not x:
        raise ValueError(m)


def store(p,value):
    if p.exists():
        require(read(p)==value,'Changed pinned environment at '+str(p))
        return
    with NamedTemporaryFile(mode='w',dir=p.parent,delete=False) as f:
        json.dump(value,f,indent=2,allow_nan=False)
        f.write('\n')
    Path(f.name).replace(p)


def assets(fetch=False):
    manifest=read(OUT/'source_files.json')
    for name,source in manifest['downloads'].items():
        path=SOFTWARE/name
        if fetch and not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            with NamedTemporaryFile(dir=path.parent,delete=False) as f:
                tmp=Path(f.name)
                try:
                    # Request the full large archive explicitly; some HF caches return
                    # an earlier small Range response for the bare URL.
                    url = source['url']
                    request = Request(url+'?download=true',headers={'Range':'bytes=0-'}) if 'size' in source else url
                    with urlopen(request,timeout=120) as resp:
                        while chunk:=resp.read(4*1024*1024):
                            f.write(chunk)
                    f.flush()
                    require(digest(tmp)==source['sha256'],'Incorrect published digest for '+name)
                    tmp.replace(path)
                finally:
                    tmp.unlink(missing_ok=True)
        require(digest(path)==source['sha256'],'Unexpected public file at '+name)
    for name,sha in manifest['reused_local_flux'].items():
        require(digest(ROOT/'artifacts/models/flux'/name)==sha,'Different local base component '+name)
    return manifest


def header():
    weights=SOFTWARE/'transformer/diffusion_pytorch_model.safetensors'
    config=read(SOFTWARE/'transformer/config.json')['quantization_config']
    with weights.open('rb') as f:
        header_bytes=struct.unpack('<Q',f.read(8))[0]
        require(2<=header_bytes<=16*1024*1024,'Invalid safetensor header length')
        d=json.loads(f.read(header_bytes))
    d.pop('__metadata__',None)
    require(config['quant_method']=='nunchaku_lite' and config['compute_dtype']=='bfloat16' and
            config['svdq_w4a4']['rank']==64 and config['svdq_w4a4']['precision']=='nvfp4' and
            config['svdq_w4a4']['group_size']==16 and config['awq_w4a16']['precision']=='int4' and
            config['awq_w4a16']['group_size']==64,'Wrong native packing')
    svdq=config['svdq_w4a4']['targets']
    awq=config['awq_w4a16']['targets']
    require(len(set(svdq))==len(svdq)==418 and len(set(awq))==len(awq)==76 and set(svdq).isdisjoint(awq),
            'Different logical projections')
    for a in svdq:
        for side in ('proj_up','proj_down'):
            require(d[a+'.'+side]['dtype']=='BF16' and d[a+'.'+side]['shape'][1]==64,'Wrong logical residual rank')
        require(d[a+'.qweight']['dtype']=='I8' and d[a+'.wscales']['dtype']=='F8_E4M3','Wrong SVDQ packed data')
    for a in awq:
        require(d[a+'.qweight']['dtype']=='I32','Wrong AWQ packed data')
    spans=sorted(tuple(v['data_offsets']) for v in d.values())
    require(len(d)==3816 and all(lo<=hi for lo,hi in spans) and all(a[1]==b[0] for a,b in zip(spans,spans[1:]))
            and spans[0][0]==0 and spans[-1][1]+header_bytes+8==weights.stat().st_size,
            'Missing data bytes in public weight archive')
    return dict(tensor_count=len(d),header_bytes=header_bytes,weight_bytes=weights.stat().st_size,
                nvfp4_svdq_targets=len(svdq),awq_w4a16_targets=len(awq),logical_residual_rank=64,
                nvfp4_group_size=16,awq_group_size=64)


def verify_env():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='', 'Run environment preflight with CUDA hidden')
    require(Path(sys.prefix).resolve()==(SOFTWARE/'env').resolve(),'Use the separate release environment')
    import torch
    import diffusers
    from diffusers import FluxPipeline,FluxTransformer2DModel
    from diffusers.quantizers.auto import AUTO_QUANTIZER_MAPPING
    manifest=assets()
    packages={dist.metadata['Name']:dist.version for dist in metadata.distributions()}
    from packaging.utils import canonicalize_name
    direct = {'torch':'2.11.0+cu128','torchvision':'0.26.0+cu128'}
    locked = {}
    for line in (OUT/'requirements.lock').read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        if '==' in line:
            name,v = line.split('==',1)
        elif ' @ ' in line:
            name,url = line.split(' @ ',1)
            require(url==manifest['wheels'][name],'Different locked '+name+' wheel')
            v = direct[name]
        elif Path(line).name=='diffusers.tar.gz':
            name,v = 'diffusers','0.44.0.dev0'
        elif Path(line).name=='nunchaku_lite-0.6.1-py3-none-any.whl':
            name,v = 'nunchaku-lite','0.6.1'
        else:
            raise ValueError('Unknown requirement '+line)
        locked[canonicalize_name(name)]=v
    require(locked=={canonicalize_name(k):v for k,v in packages.items()},'Installed packages differ from release lock')
    require(torch.__version__=='2.11.0+cu128' and torch.version.cuda=='12.8'
            and metadata.version('torchvision')=='0.26.0+cu128' and diffusers.__version__=='0.44.0.dev0'
            and 'nunchaku_lite' in AUTO_QUANTIZER_MAPPING and not torch.cuda.is_initialized(),
            'Incompatible Torch or native upstream loader')
    import tarfile
    code=['src/diffusers/quantizers/nunchaku/'+p for p in ('__init__.py','nunchaku_quantizer.py','utils.py')]
    code+=['src/diffusers/quantizers/auto.py','src/diffusers/pipelines/flux/pipeline_flux.py',
           'src/diffusers/models/transformers/transformer_flux.py','src/diffusers/schedulers/scheduling_flow_match_euler_discrete.py']
    from hashlib import sha256
    actual={}
    with tarfile.open(SOFTWARE/'diffusers.tar.gz') as archive:
        for name in code:
            src=archive.extractfile('diffusers-'+manifest['diffusers_revision']+'/'+name).read()
            installed=Path(diffusers.__file__).parent/name.removeprefix('src/diffusers/')
            require(sha256(src).hexdigest()==digest(installed),'Installed source differs at '+name)
            actual[name]=digest(installed)
    env=dict(source_manifest=digest(OUT/'source_files.json'),interpreter=platform.python_version(),
             machine=platform.machine(),python_prefix=str(Path(sys.prefix).relative_to(ROOT)),torch=str(torch.__version__),
             torchvision=metadata.version('torchvision'),cuda_runtime=torch.version.cuda,diffusers=diffusers.__version__,
             native_quantizer=AUTO_QUANTIZER_MAPPING['nunchaku_lite'].__name__,flux_model=FluxTransformer2DModel.__name__,
             pipeline=FluxPipeline.__name__,packages=dict(sorted(packages.items())),installed_diffusers_source=actual,
             model=header(),source_weights_sha256=manifest['downloads']['transformer/diffusion_pytorch_model.safetensors']['sha256'])
    store(OUT/'environment.json',env)
    return env


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('fetch','verify'))
    stage=parser.parse_args().stage
    if stage=='fetch':
        assets(fetch=True)
    else:
        print(json.dumps(verify_env()['model'],indent=2))
