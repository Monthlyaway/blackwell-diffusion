"""Build and audit two standalone SM120a Nunchaku rank-32 quantizers without a CUDA device."""
import argparse
from collections import Counter
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sysconfig
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'artifacts/software/sana_attention_bias'
DEFAULT_OUTPUT=ROOT/'artifacts/software/pixart_lattice_down'
KERNEL=ROOT/'src/blackwell_quant/research/cuda/lattice_down.cu'
COMMIT='c01772562ab103d4958349250df626696d763d89'
SPDLOG='27cb4c76708608465c413f6d0e6b8d99a4d84302'
WHEEL_SHA='ce1897045c89c91a598e6d8eed1be29015cd378768d39ae8436b1a5b063824bb'
TOOLCHAIN_SHA='070e629b5a7daf452a128db0e4f21fb1960b43cbe46aae7f036fd3783da31660'
EXTERNAL_HEADERS_SHA='ae6bc0c65def8d44260b3e419a38bfd9fc02bff0df2013c347efc2a9ba09b64f'
LIBRARY='libpixart_lattice_down.so'
PLAIN,LATTICE='bw_rank32_plain','bw_rank32_lattice'
RED='REDG.E.ADD.F32.FTZ.RN.STRONG.GPU'
MMA='HMMA.16816.F32.BF16'
HEADERS=('src/common.h','src/Tensor.h','src/kernels/utils.cuh','src/kernels/dispatch_utils.h',
         *('src/kernels/zgemm/'+p+'.cuh' for p in ('gemm_base','gemm_utils','mma_earlycuda','lora','gemm_w4a4')))
ORIGINAL='                reduce_add_pred(&ptrlane[offset], val[i].data[j], pred);'
PATCHED='''                float partial = val[i].data[j];
                if constexpr (std::is_same_v<Config, PixArtLatticeBF16>) {
                    const float limit = static_cast<float>((1u << 24) / gridDim.y);
                    partial = fminf(limit, fmaxf(-limit, nearbyintf(partial * 0x1p12f))) * 0x1p-12f;
                }
                reduce_add_pred(&ptrlane[offset], partial, pred);'''


def require(test,message):
    if not test:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def manifest_sha(mapping):
    return hashlib.sha256(json.dumps(mapping,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def run(args,*,cwd=None):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',LC_ALL='C',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    return subprocess.run(args,cwd=cwd,env=env,text=True,stdout=subprocess.PIPE,check=True).stdout


def prepare_headers(source,work):
    def git(*args):
        return run(['git','-C',source,*args])
    require(git('rev-parse','HEAD').strip()==COMMIT,'Wrong Nunchaku v1.0.2 source')
    sub=source/'third_party/spdlog'
    require(SPDLOG in git('ls-tree',COMMIT,'third_party/spdlog') and
            run(['git','-C',sub,'rev-parse','HEAD']).strip()==SPDLOG and
            not run(['git','-C',sub,'status','--porcelain','--untracked-files=all','--','include']).strip(),
            'Unexpected spdlog dependency')
    digests={}
    for name in HEADERS:
        original=git('show',f'{COMMIT}:{name}')
        digests[name]=hashlib.sha256(original.encode()).hexdigest()
        require(sha(source/name)==digests[name],'Changed Nunchaku CUDA input '+name)
        target=work/name
        target.parent.mkdir(exist_ok=True,parents=True)
        if name.endswith('/lora.cuh'):
            require(original.count(ORIGINAL)==1,'Unmatched rank accumulation site')
            original=original.replace(ORIGINAL,PATCHED)
        target.write_text(original)
    return digests


def sass_functions(sass):
    pieces=re.split(r'^\s*Function\s+:\s*(\w+)\s*$',sass,flags=re.M)
    names=pieces[1::2]
    arch=set(re.findall(r'^arch = (\S+)\s*$',sass,re.M))
    require(set(names)=={PLAIN,LATTICE} and len(names)==2 and arch=={'sm_120a'},f'Unexpected cubin symbols or architectures: {names}, {arch}')
    return dict(zip(pieces[1::2],pieces[2::2],strict=True))


def audit_function(name,body):
    # Trace every atomic's data register through the disassembled arithmetic.
    # HMMA.16816 writes four FP32 registers per lane.
    values={}
    counts=Counter()
    reductions=[]
    line_re=re.compile(r'^\s*/\*([0-9a-f]+)\*/\s+(?:@!?[UP]\w*\s+)?([\w.]+)\s+(.+?)(?:\s+[&?]|;)',re.M)
    for offset,op,operands in line_re.findall(body):
        args=[x.strip().replace('.reuse','') for x in operands.split(',')]
        counts[op]+=1
        if op==RED:
            value=values.get(args[-1])
            require(value==('scaled_back' if name==LATTICE else 'mma'),f'{name}: unexpected data path into RED at 0x{offset}: {value}')
            reductions.append(offset)
            continue
        dst=args[0]
        if not re.fullmatch(r'R\d+',dst):
            continue
        if op==MMA:
            for i in range(4):
                values['R'+str(int(dst[1:])+i)]='mma'
            continue
        v=values.get(args[1]) if len(args)>1 else None
        state=None
        if op=='FMUL' and len(args)==3:
            if v=='mma' and args[2]=='4096':
                state='scaled_up'
            elif v=='clamped' and args[2]=='0.000244140625':
                state='scaled_back'
        elif op=='FRND' and v=='scaled_up':
            state='nearest_even'
        elif op=='FMNMX' and len(args)==4:
            if v=='nearest_even' and re.fullmatch(r'-UR\d+',args[2]) and args[3]=='!PT':
                state=('lower_bound',args[2][1:])
            elif v==('lower_bound',args[2]) and args[3]=='PT':
                state='clamped'
        elif op=='MOV' and v:
            state=v
        values[dst]=state
    fp4='F2FP.SATFINITE.E2M1.F32.PACK_AB_MERGE_C'
    fp8='F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C'
    require(counts[MMA]>0 and counts[fp4]>0 and counts[fp8]>0 and reductions and
            counts['FRND']==(len(reductions) if name==LATTICE else 0),'Missing expected quantization, MMA or rounding instruction')
    return dict(mma_bf16=counts[MMA],packed_e2m1=counts[fp4],packed_e4m3=counts[fp8],frnd=counts['FRND'],
                red_add_f32=len(reductions),verified_atomic_pcs=reductions)


def build(source,cuda,output,binutils):
    output.mkdir(parents=True,exist_ok=True)
    nvcc=cuda/'bin/nvcc'
    dump=binutils/'cuobjdump'
    nvdisasm=binutils/'nvdisasm'
    spdlog=source/'third_party/spdlog/include'
    dist=importlib.metadata.distribution('nunchaku')
    wheel,=[Path(dist.locate_file(p)) for p in dist.files if str(p).startswith('nunchaku/_C.') and str(p).endswith('.so')]
    require(dist.version=='1.0.2+torch2.7' and sha(wheel)==WHEEL_SHA,'Different original Nunchaku wheel')
    nvcc_version=run([nvcc,'--version'])
    require('V12.8.93' in nvcc_version and 'V12.8' in run([dump,'--version']),'Expected CUDA 12.8 compiler and binary utilities')
    cudart=cuda/'lib/libcudart.so.12'
    tools=[nvcc,cuda/'bin/ptxas',cuda/'bin/fatbinary',cuda/'bin/cudafe++',cuda/'nvvm/bin/cicc',dump,nvdisasm,
           cuda/'nvvm/libdevice/libdevice.10.bc',cuda/'bin/nvlink',cuda/'bin/bin2c',cuda/'lib/libcudadevrt.a',cudart,cuda/'bin/nvcc.profile']
    toolchain={p.name:sha(p) for p in tools}
    require(manifest_sha(toolchain)==TOOLCHAIN_SHA,'Different compiler, device runtime or binary inspection tool')
    cublas=Path(importlib.metadata.distribution('nvidia-cublas-cu12').locate_file('nvidia/cublas/include'))
    with (output/'build.lock').open('a') as lock, TemporaryDirectory(dir=output) as tmp:
        fcntl.flock(lock,fcntl.LOCK_EX)
        work=Path(tmp)
        upstream=prepare_headers(source,work)
        script=work/'exports.map'
        script.write_text('{ global: bw_lattice_down; local: *; };\n')
        includes=[work/'src/kernels/zgemm',work/'src',spdlog,cublas]
        flags=['--threads=1','-std=c++20','-O3','-DENABLE_BF16=1','-DBUILD_NUNCHAKU=1','--expt-relaxed-constexpr',
               '--expt-extended-lambda','--ptxas-options=--allow-expensive-optimizations=true','-gencode','arch=compute_120a,code=sm_120a',
               '-Xcompiler=-fPIC,-fvisibility=hidden','--cudart=shared']
        # NVCC's non-debug device output embeds an absolute __FILE__ for asserts.
        # A stable relative translation unit and include paths also stabilize its internal module ID.
        (work/KERNEL.name).write_bytes(KERNEL.read_bytes())
        inc=['-I'+(str(p.relative_to(work)) if p.is_relative_to(work) else str(p)) for p in includes]
        run([nvcc,*flags,*inc,'-MD','-MF','headers.d','-c',KERNEL.name,'-o','kernel.o'],cwd=work)
        run([nvcc,'--threads=1','-gencode','arch=compute_120a,code=sm_120a','--cudart=shared','--shared','-L'+str(cuda/'lib'),'-Xlinker=--no-undefined',
             '-Xlinker=--version-script=exports.map','-Xlinker=--build-id=none','kernel.o','-o',LIBRARY],cwd=work)
        so=work/LIBRARY
        # NVCC 12.8 writes per-process names to the local host symbol table.
        # Removing these gives identical ELF bytes across separate build roots.
        run(['strip','--strip-unneeded',so])
        exports=[s.split()[-1] for s in run(['nm','-D','--defined-only',so]).splitlines()]
        require(exports==['bw_lattice_down'],'Unexpected exported library ABI')
        sass=run([dump,'--dump-sass',so])
        functions=sass_functions(sass)
        stats={name:audit_function(name,body) for name,body in functions.items()}
        for key in ('mma_bf16','packed_e2m1','packed_e4m3','red_add_f32'):
            require(stats[PLAIN][key]==stats[LATTICE][key],f'Plain and lattice {key} counts differ')
        (work/'kernel.sass').write_text(sass)
        run([dump,'--extract-elf','all',LIBRARY],cwd=work)
        cubins=sorted(work.glob('*.cubin'))
        require(cubins,'No SM120a ELF was extracted')
        depfile=(work/'headers.d').read_text().replace('\\\n',' ')
        deps=[Path(p) for p in depfile.split(':',1)[1].split()]
        # Record every compiler-selected CUDA, cuBLAS and spdlog header, plus
        # upstream headers that are checked above against the pinned git blobs.
        extra={}
        for p in deps:
            for label,base in [('cuda',cuda),('cublas',cublas),('spdlog',spdlog)]:
                if p.is_relative_to(base):
                    extra[label+'/'+os.path.normpath(str(p.relative_to(base)))]=sha(p)
        require(manifest_sha(extra)==EXTERNAL_HEADERS_SHA,'Different compiler-selected CUDA, cuBLAS or spdlog headers')
        receipt=dict(abi=1,library=LIBRARY,library_sha256=sha(so),source_commit=COMMIT,wheel_version=dist.version,
                     wheel_sha256=WHEEL_SHA,spdlog_commit=SPDLOG,nvcc='12.8.93',host_compiler=run(['g++','--version']).splitlines()[0],
                     tool_sha256=toolchain,cudart_sha256=sha(cudart),compile_flags=flags,
                     source_sha256=sha(KERNEL),build_script_sha256=sha(Path(__file__)),upstream_headers=upstream,
                     patched_lora_sha256=sha(work/'src/kernels/zgemm/lora.cuh'),external_headers=extra,
                     cubins={p.name:sha(p) for p in cubins},sass_sha256=sha(work/'kernel.sass'),kernels=stats,
                     grid_exp=-12,grid_y='padded_k / 128',partial_limit='floor(2^24 / grid_y)',gpu_executed=False)
        (work/'build.json').write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n')
        # Publish the receipt last. Concurrent builds are serialized by the lock.
        for p in [*cubins,work/'kernel.sass',so,work/'build.json']:
            p.replace(output/p.name)
    return receipt


def verify_package(output,binutils):
    """Inspect the published ELF and its evidence using offline binary tools."""
    receipt=json.loads((output/'build.json').read_text())
    require(receipt['source_commit']==COMMIT and receipt['wheel_sha256']==WHEEL_SHA and
            receipt['source_sha256']==sha(KERNEL) and receipt['build_script_sha256']==sha(Path(__file__)) and
            receipt['grid_exp']==-12 and receipt['gpu_executed'] is False and
            receipt['library']==LIBRARY and receipt['library_sha256']==sha(output/LIBRARY) and
            manifest_sha(receipt['tool_sha256'])==TOOLCHAIN_SHA and
            manifest_sha(receipt['external_headers'])==EXTERNAL_HEADERS_SHA,'Changed lattice build or its inputs')
    expected=receipt['cubins']
    require(expected and all(Path(k).name==k and k.endswith('.sm_120a.cubin') and sha(output/k)==v for k,v in expected.items()),
            'Changed SM120a cubin')
    sass=run([binutils/'cuobjdump','--dump-sass',output/LIBRARY])
    require(hashlib.sha256(sass.encode()).hexdigest()==receipt['sass_sha256']==sha(output/'kernel.sass') and
            {k:audit_function(k,v) for k,v in sass_functions(sass).items()}==receipt['kernels'],
            'Installed kernel instructions differ from the build receipt')
    return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=BASE/'source')
    parser.add_argument('--cuda',type=Path,default=BASE/'cuda')
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--binutils',type=Path,default=Path(sysconfig.get_path('purelib'))/'triton/backends/nvidia/bin')
    parser.add_argument('--verify-only',action='store_true',help='Inspect the existing ELF and SASS, without rebuilding or loading CUDA')
    args=parser.parse_args()
    result=(verify_package(args.output,args.binutils) if args.verify_only else
            build(*(p.resolve() for p in (args.source,args.cuda,args.output,args.binutils))))
    print(result['library_sha256'],args.output/LIBRARY)
    for name,stats in result['kernels'].items():
        print(name, {k:v for k,v in stats.items() if k!='verified_atomic_pcs'})
