"""Compile Nunchaku's stock and stored-E4M3-scale activation encoders without a CUDA device."""
import argparse
from collections import Counter
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sysconfig
from tempfile import TemporaryDirectory

import build_pixart_lattice_down as upstream

ROOT = upstream.ROOT
OUT = ROOT / 'artifacts/software/pixart_stored_scale'
KERNEL = ROOT / 'src/blackwell_quant/research/cuda/stored_scale.cu'
HEADER = 'src/kernels/zgemm/gemm_w4a4.cuh'
SO = 'libpixart_stored_scale.so'
PLAIN, RECODE = 'bw_scale_control', 'bw_scale_recode'
ABI = 'bw_stored_scale'
run, sha, require = upstream.run, upstream.sha, upstream.require
FLAGS = ['--threads=1', '-std=c++20', '-O3', '-DENABLE_BF16=1', '-DBUILD_NUNCHAKU=1',
         '--expt-relaxed-constexpr', '--expt-extended-lambda', '--ptxas-options=--allow-expensive-optimizations=true',
         '-gencode', 'arch=compute_120a,code=sm_120a', '-Xcompiler=-fPIC,-fvisibility=hidden', '--cudart=shared']

PACKED = '        fp8scale[1] = quantize_float4_fp8(make_float4(scale[1][0], scale[1][1], scale[1][2], scale[1][3]));'
RECIPROCAL = """
        if constexpr (std::is_same_v<Config, StoredScaleBF16>) {
#pragma unroll
            for (int row = 0; row < 2; ++row) {
#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const uint16_t packed = uint16_t(fp8scale[row] >> (16 * pair));
                    uint32_t halves;
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halves) : "h"(packed));
                    __half2 h;
                    memcpy(&h, &halves, sizeof(h));
                    const float2 s = __half22float2(h);
                    rscale[row][2*pair] = s.x == 0 ? 0.0f : cuda_frcp(s.x);
                    rscale[row][2*pair+1] = s.y == 0 ? 0.0f : cuda_frcp(s.y);
                }
            }
        }
"""
PACK = '                qpacks[j][i] = quantize_float2_fp4(fval) << (laneId % 4 * 8);'
NEW_PACK = """                if constexpr (std::is_same_v<Config, StoredScaleBF16>) {
                    // BF16 inputs and E4M3 scales leave more than an FP16 half-ULP between a
                    // non-tie and each E2M1 boundary. Remove reciprocal approximation at ties.
                    fval = __half22float2(__float22half2_rn(fval));
                    const uint32_t codes = rscale[j][i/2] == 0.0f ? 0u : quantize_float2_fp4(fval);
                    qpacks[j][i] = codes << (laneId % 4 * 8);
                } else {
                    qpacks[j][i] = quantize_float2_fp4(fval) << (laneId % 4 * 8);
                }"""


def patch_header(header):
    require(header.count(PACKED) == header.count(PACK) == 1, 'Unexpected source at NVFP4 quantizer')
    return header.replace(PACKED, PACKED + '\n' + RECIPROCAL).replace(PACK, NEW_PACK)


def headers(source, work):
    require(run(['git','-C',source,'rev-parse','HEAD']).strip() == upstream.COMMIT, 'Wrong upstream source')
    sub = source / 'third_party/spdlog'
    require(run(['git','-C',sub,'rev-parse','HEAD']).strip() == upstream.SPDLOG and
            not run(['git','-C',sub,'status','--porcelain','--','include']).strip(), 'Wrong spdlog headers')
    original = {}
    for name in upstream.HEADERS:
        data = run(['git','-C',source,'show',f'{upstream.COMMIT}:{name}'])
        original[name] = hashlib.sha256(data.encode()).hexdigest()
        require(original[name] == sha(source/name), 'Locally changed upstream CUDA header ' + name)
        target = work / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(patch_header(data) if name == HEADER else data)
    return original


def audit(sass):
    blocks = re.split(r'^\s*Function\s+:\s*(\w+)\s*$', sass, flags=re.M)
    functions = dict(zip(blocks[1::2], blocks[2::2], strict=True))
    require(set(functions) == {PLAIN, RECODE} and len(blocks)==5 and
            set(re.findall(r'^arch = (\S+)\s*$', sass, re.M)) == {'sm_120a'}, 'Unexpected CUDA image')
    counts = {}
    for name, body in functions.items():
        atom = upstream.audit_function(upstream.PLAIN, body)
        instructions = Counter(re.findall(r'^\s*/\*[0-9a-f]+\*/\s+(?:@!?[UP]\w*\s+)?([\w.]+)', body, re.M))
        counts[name] = dict(**atom, instruction_count=sum(instructions.values()), instructions=dict(sorted(instructions.items())))
    for key in ('mma_bf16','packed_e2m1','packed_e4m3','red_add_f32'):
        require(counts[PLAIN][key] == counts[RECODE][key], 'Different native instruction count for ' + key)
    for op, factor in (('F2FP.F16.E4M3.UNPACK_B', 'packed_e4m3'), ('F2FP.F16.F32.PACK_AB', 'packed_e2m1')):
        require(counts[PLAIN]['instructions'].get(op,0) == 0
                and counts[RECODE]['instructions'].get(op,0) == counts[RECODE][factor],
                'Missing stored-scale decode or midpoint-correction instructions')
    return counts


def resources(dump, library):
    raw = run([dump,'--dump-resource-usage',library])
    rows = re.findall(r'Function (bw_scale_\w+):\s*REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)', raw)
    require({r[0] for r in rows} == {PLAIN,RECODE} and len(rows)==2, 'Missing native resource usage')
    return {name:dict(registers=int(reg), stack_bytes=int(stack), static_shared_bytes=int(shared), local_bytes=int(local))
            for name,reg,stack,shared,local in rows}


def build(source, cuda, output, binutils):
    output.mkdir(parents=True, exist_ok=True)
    dist = importlib.metadata.distribution('nunchaku')
    wheel, = [Path(dist.locate_file(p)) for p in dist.files if str(p).startswith('nunchaku/_C.') and str(p).endswith('.so')]
    require(dist.version == '1.0.2+torch2.7' and sha(wheel) == upstream.WHEEL_SHA, 'Wrong installed native wheel')
    nvcc, dump = cuda/'bin/nvcc', binutils/'cuobjdump'
    cublas = Path(importlib.metadata.distribution('nvidia-cublas-cu12').locate_file('nvidia/cublas/include'))
    tools = [nvcc, cuda/'bin/ptxas', cuda/'bin/fatbinary', cuda/'bin/cudafe++', cuda/'nvvm/bin/cicc', dump,
             binutils/'nvdisasm', cuda/'nvvm/libdevice/libdevice.10.bc', cuda/'bin/nvlink', cuda/'bin/bin2c',
             cuda/'lib/libcudadevrt.a', cuda/'lib/libcudart.so.12', cuda/'bin/nvcc.profile']
    toolchain = {p.name:sha(p) for p in tools}
    require(upstream.manifest_sha(toolchain) == upstream.TOOLCHAIN_SHA, 'Different CUDA 12.8.93 compiler tools')
    with (output/'build.lock').open('a') as lock, TemporaryDirectory(dir=output) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX)
        work = Path(tmp)
        original = headers(source, work)
        (work/KERNEL.name).write_bytes(KERNEL.read_bytes())
        (work/'exports.map').write_text('{ global: '+ABI+'; local: *; };\n')
        spdlog = source/'third_party/spdlog/include'
        run([nvcc,*FLAGS,'-Isrc/kernels/zgemm','-Isrc','-I'+str(spdlog),'-I'+str(cublas),
             '-MD','-MF','headers.d','-c',KERNEL.name,'-o','kernel.o'], cwd=work)
        run([nvcc,'-gencode','arch=compute_120a,code=sm_120a','--shared','--cudart=shared','-L'+str(cuda/'lib'),
             '-Xlinker=--no-undefined','-Xlinker=--version-script=exports.map','-Xlinker=--build-id=none','kernel.o','-o',SO], cwd=work)
        lib = work/SO
        run(['strip','--strip-unneeded',lib])
        require([s.split()[-1] for s in run(['nm','-D','--defined-only',lib]).splitlines()] == [ABI], 'Unexpected host ABI')
        sass = run([dump,'--dump-sass',lib])
        stats = audit(sass)
        (work/'kernel.sass').write_text(sass)
        run([dump,'--extract-elf','all',SO], cwd=work)
        cubins = sorted(work.glob('*.cubin'))
        require(cubins and all(x.name.endswith('.sm_120a.cubin') for x in cubins), 'Wrong cubin architecture')
        deps = (work/'headers.d').read_text().replace(chr(92)+'\n', ' ').split(':', 1)[1].split()
        external = {}
        for dep in map(Path, deps):
            for label, base in [('cuda',cuda),('cublas',cublas),('spdlog',spdlog)]:
                if dep.is_relative_to(base):
                    external[label+'/'+os.path.normpath(str(dep.relative_to(base)))] = sha(dep)
        require(upstream.manifest_sha(external) == upstream.EXTERNAL_HEADERS_SHA, 'Different compiler-selected external headers')
        receipt = dict(abi=ABI, library=SO, library_sha256=sha(lib), library_bytes=lib.stat().st_size,
            builder_sha256=sha(Path(__file__)), shared_builder_sha256=sha(Path(upstream.__file__)),
            kernel_sha256=sha(KERNEL), upstream_commit=upstream.COMMIT, original_headers=original,
            changed_header=HEADER, patched_header_sha256=sha(work/HEADER), native_lora_sha256=sha(work/'src/kernels/zgemm/lora.cuh'),
            compiler_tools=toolchain, external_headers_sha256=upstream.manifest_sha(external), flags=FLAGS,
            wheel_sha256=upstream.WHEEL_SHA, resources=resources(dump,lib), kernels=stats, sass_sha256=sha(work/'kernel.sass'),
            cubins={x.name:dict(sha256=sha(x),bytes=x.stat().st_size) for x in cubins}, gpu_executed=False)
        (work/'build.json').write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n')
        for p in [*cubins, lib, work/'kernel.sass', work/'build.json']:
            p.replace(output/p.name)
    return receipt


def verify(output, binutils):
    r = json.loads((output/'build.json').read_text())
    require(r['abi']==ABI and r['library']==SO and r['builder_sha256']==sha(Path(__file__))
            and r['shared_builder_sha256']==sha(Path(upstream.__file__)) and r['kernel_sha256']==sha(KERNEL)
            and r['upstream_commit']==upstream.COMMIT and r['wheel_sha256']==upstream.WHEEL_SHA
            and r['library_sha256']==sha(output/SO) and r['library_bytes']==(output/SO).stat().st_size
            and r['flags']==FLAGS and r['native_lora_sha256']==r['original_headers']['src/kernels/zgemm/lora.cuh']
            and upstream.manifest_sha(r['compiler_tools'])==upstream.TOOLCHAIN_SHA
            and r['external_headers_sha256']==upstream.EXTERNAL_HEADERS_SHA and r['gpu_executed'] is False,
            'Stored scale build or research source changed')
    sass = run([binutils/'cuobjdump','--dump-sass',output/SO])
    require(hashlib.sha256(sass.encode()).hexdigest()==r['sass_sha256']==sha(output/'kernel.sass') and
            audit(sass)==r['kernels'] and resources(binutils/'cuobjdump',output/SO)==r['resources'] and bool(r['cubins']) and all(Path(k).name==k and k.endswith('.sm_120a.cubin') and
            sha(output/k)==d['sha256'] and (output/k).stat().st_size==d['bytes'] for k,d in r['cubins'].items()),
            'Different installed SM120a instructions')
    return r


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=upstream.BASE/'source')
    p.add_argument('--cuda',type=Path,default=upstream.BASE/'cuda')
    p.add_argument('--output',type=Path,default=OUT)
    p.add_argument('--binutils',type=Path,default=Path(sysconfig.get_path('purelib'))/'triton/backends/nvidia/bin')
    p.add_argument('--verify-only',action='store_true')
    a = p.parse_args()
    result = verify(a.output,a.binutils) if a.verify_only else build(a.source.resolve(),a.cuda.resolve(),a.output.resolve(),a.binutils.resolve())
    print(result['library_sha256'], {k:d['instruction_count'] for k,d in result['kernels'].items()})
