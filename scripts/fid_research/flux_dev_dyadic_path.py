"""CPU proof of packed FLUX.1-dev FF2 smoothing and GEMM-alpha transport through the wheel."""
import inspect
import json
import os
import struct
from pathlib import Path
from unittest.mock import patch

from diffusers import FluxTransformer2DModel
import nunchaku
from nunchaku.models import attention
from nunchaku.models.transformers import transformer_flux_v2 as installed
from nunchaku.models.transformers import utils as build
from nunchaku.ops import gemm
from safetensors import safe_open
from safetensors.torch import load, save
import torch
from torch import nn

from blackwell_quant.research import flux_dev
import flux_dev_text_ff_smooth_floor as prior

ROOT, read, require, digest = prior.ROOT, prior.read, prior.require, prior.digest
NAMES = tuple(prior.capture.LAYERS)
EXPONENTS = tuple(range(-3, 4))
WORD = prior.sha


def words(t):
    return WORD(t.detach().reshape(-1))


class TextFFSlice(nn.Module):
    """Retain exactly the two teacher feedforwards while using the wheel's regular FF replacement."""
    def __init__(self, config):
        super().__init__()
        prefix = FluxTransformer2DModel.from_config(config, num_layers=2, num_single_layers=0)
        self.transformer_blocks = nn.ModuleList()
        for source in prefix.transformer_blocks:
            block = nn.Module()
            block.ff_context = source.ff_context
            self.transformer_blocks.append(block)

    def _patch_model(self, **opts):
        for block in self.transformer_blocks:
            block.ff_context = attention.NunchakuFeedForward(block.ff_context, **opts)
        return self


def check_sources():
    previous = read(prior.OUT/'protocol.json')['kernel']
    files = previous['checked_files']
    binary = next(Path(nunchaku.__file__).parent.glob('_C.*.so'))
    require(all(digest(ROOT/p) == h for p,h in files.items()) and
            digest(Path(installed.__file__)) == previous['installed_flux_driver_sha256'] and
            digest(binary) == previous['binary_sha256'], 'Different Nunchaku wheel or CUDA source')
    kernel = ROOT/'vendor/nunchaku/src/kernels/zgemm'
    fp4 = (kernel/'gemm_w4a4.cuh').read_text()
    launch = (kernel/'gemm_w4a4_launch_impl.cuh').read_text()
    combine = (kernel/'gemm_base.cuh').read_text()
    require(fp4.index('pack.data[i] *= alpha;') < fp4.index('auto f16psum = packed_fp32_to_fp16(fpsum);')
            < fp4.index('Epilogue()(binfo, f16psum, M, N, K, epilogueArgs);') and
            'float alpha, // per-tensor scale of weight' in fp4 and 'assert(!act_unsigned)' in launch and
            'constexpr bool USE_UNSIGNED = !USE_FP4;' in launch and '.shift_value   = USE_FP4 ? 0.0f : SHIFT_GELU' in launch and
            'h2div(tmp[j].data[0], ws1)' in fp4 and 'operator()<EpilogueQuantize, typename Epilogues::EpilogueGelu>' in launch and
            'MidEpilogue, typename LoraDown::EpilogueLoraDown, NextEpilogue,' in ' '.join(launch.split()) and
            '(run.template operator()<Is>(), ...)' in combine and 'arg23: float' in gemm.ops.gemm_w4a4.__doc__,
            'Changed compiled interface or FP4 epilogue order')
    require('self.ff_context = NunchakuFeedForward(block.ff_context, **kwargs)' in inspect.getsource(installed.NunchakuFluxTransformerBlock.__init__),
            'Different FF2 runtime class')
    paths = [Path(installed.__file__),Path(build.__file__),Path(gemm.__file__),Path(nunchaku.utils.__file__),
             Path(flux_dev.__file__),kernel/'gemm_base.cuh',Path(__file__)]
    return dict(upstream_source_sha256={**files, **{str(p.resolve().relative_to(ROOT)):digest(p) for p in paths}},
                binary_sha256=previous['binary_sha256'],wheel_tag_commit=previous['tag_commit'],
                previous_dispatch_protocol_sha256=digest(prior.OUT/'protocol.json'))


def exact_shift(t, k):
    require(t.dtype == torch.bfloat16 and torch.all(torch.isfinite(t)) and torch.all(t > 0), 'Unexpected physical words')
    ideal = t.double() * 2.**k
    saved = ideal.bfloat16()
    require(torch.equal(saved.double(),ideal) and torch.equal((saved.double()*2.**-k).bfloat16(),t),
            'Unrepresentable dyadic setting')
    return saved


def trace(ff, wanted_alpha):
    a, b = ff.net[0].proj, ff.net[2]
    x = torch.empty((1,512,3072),dtype=torch.bfloat16,device='meta')
    # Only replace the first input quantizer and the final extension entry. Both installed Python GEMM wrappers run.
    with patch.object(a,'quantize',return_value=(None,None,None)), patch.object(gemm.ops,'gemm_w4a4') as launches:
        out = ff(x)
    require(len(launches.call_args_list)==2 and out.shape==x.shape, 'Expected one fused and one ordinary FP4 launch')
    names = inspect.signature(gemm.svdq_gemm_w4a4_cuda)
    first, second = [names.bind(*c.args).arguments for c in launches.call_args_list]
    require(first['out'] is None and first['wgt'] is a.qweight and first['alpha'] is a.wtscale and
            first['smooth_factor'] is b.smooth_factor and first['smooth_factor'] is not b.smooth_factor_orig and
            first['lora_down'] is b.proj_down and first['qout'] is second['act'] and first['oscales'] is second['ascales'] and
            first['lora_act_out'] is second['lora_act_in'] and first['oscales'].dtype == torch.float8_e4m3fn and
            first['oscales'].shape == (768,512) and first['qout'].shape == (512,6144) and first['lora_act_out'].shape == (512,32)
            and second['wgt'] is b.qweight and second['wscales'] is b.wscales and second['wcscales'] is b.wcscales
            and second['bias'] is b.bias and second['lora_up'] is b.proj_up and second['smooth_factor'] is None
            and second['alpha'] is b.wtscale and not second['act_unsigned'] and first['fp4'] and second['fp4']
            and first['lora_scales'] == second['lora_scales'] == [1.,1.], 'Wrong encoder/weight/bias/LoRA routing')
    # Float conversion uses the one-element Tensor scalar protocol accepted by the pybind floating-point caster.
    alpha = second['alpha']
    require(isinstance(alpha,torch.Tensor) and alpha.shape==(1,) and alpha.dtype==torch.bfloat16 and alpha.device.type=='cpu'
            and float(alpha)==float(wanted_alpha) and struct.unpack('<f',struct.pack('<f',float(alpha)))[0]==float(alpha),
            'Lossy packed BF16 to C++ float alpha')
    return float(alpha)


@torch.inference_mode()
def check_path():
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Use the CPU-only verifier with CUDA_VISIBLE_DEVICES empty')
    sources = check_sources()
    provenance = flux_dev.provenance('native')
    cpu_receipt = read(prior.OUT/'results.json')['results']
    copied = {}
    blocks = [f'transformer_blocks.{i}.mlp_context_fc' for i in range(2)]
    with safe_open(str(flux_dev.NATIVE_FILE),framework='pt',device='cpu') as file:
        meta = file.metadata()
        q = json.loads(meta['quantization_config'])
        require(q['weight']['dtype']==q['activation']['dtype']=='fp4_e2m1_all' and
                q['weight']['group_size']==q['activation']['group_size']==16, 'Not an official FP4 block16 checkpoint')
        for key in file.keys():
            if any(key.startswith(prefix+fc+'.') for prefix in blocks for fc in ('1','2')):
                copied[key] = file.get_tensor(key)
    require(len(copied)==32, 'Missing fields at the four selected native projections')
    hashes = {key:words(t) for key,t in copied.items()}
    results = {}
    for block,name in zip(blocks,NAMES,strict=True):
        original = cpu_receipt[name]['physical']
        require(hashes[block+'2.smooth']==original['variants']['unit']['active_packed_sha256'] and
                hashes[block+'2.wtscale']==original['fixed']['wtscale'], 'Different original packed candidate fields')
        results[name] = dict(archived_original_smooth_sha256=hashes[block+'2.smooth_orig'],settings={})
    for k in EXPONENTS:
        overlay = {}
        for b in blocks:
            for field in ('smooth','wtscale'):
                key = b+'2.'+field
                overlay[key] = exact_shift(copied[key],k)
        # Full native checkpoint keys and exact BF16 bytes survive the safetensors serializer.
        roundtrip = load(save(overlay))
        require(all(torch.equal(t,roundtrip[key]) for key,t in overlay.items()),'Checkpoint serialization differed')
        selected = {**copied,**roundtrip}
        # Use the real from_pretrained/_build_model logic, including convert_flux_state_dict, scalar extraction,
        # injected unit wcscales and load_state_dict. Replace the full read and the model breadth to bound CPU memory.
        with patch.object(build,'load_state_dict_in_safetensors',return_value=(selected,meta)),\
             patch.object(installed.NunchakuFluxTransformer2DModelV2,'from_config',side_effect=TextFFSlice),\
             patch.object(installed,'get_precision',return_value='fp4'):
            model = installed.NunchakuFluxTransformer2DModelV2.from_pretrained(str(flux_dev.NATIVE_FILE),
                        device='cpu',torch_dtype=torch.bfloat16).eval()
        converted = installed.convert_flux_state_dict(selected)
        state = model.state_dict()
        for key,t in state.items():
            if key in converted:
                require(torch.equal(t.view(torch.uint8),converted[key].view(torch.uint8)), 'Unexpected loaded parameter change '+key)
            else:
                require(key.endswith('.wcscales') and (t==1).all(),'Unexpected inferred parameter '+key)
        for b,name in zip(blocks,NAMES,strict=True):
            ff = model.get_submodule(name.removesuffix('.net.2'))
            weight = ff.net[2]
            require(weight.wtscale is converted[name+'.wtscale'] and weight.precision=='nvfp4' and weight.rank==32
                    and weight.group_size==16 and '.wtscale' not in state and name+'.wtscale' not in state,
                    'Scalar unexpectedly became a registered parameter or changed representation')
            alpha = trace(ff,overlay[b+'2.wtscale'])
            logical = prior.packed.packed_vector(weight.smooth_factor)
            old_logical = prior.packed.packed_vector(copied[b+'2.smooth'])
            require(torch.equal(logical,exact_shift(old_logical,k)), 'Scaling altered the native smoothing order')
            results[name]['settings'][str(k)] = dict(alpha=alpha, packed_smooth_sha256=words(weight.smooth_factor),
                logical_smooth_sha256=words(logical), saved_alpha_bf16_sha256=words(weight.wtscale),
                runtime_alpha_fp32_sha256=words(torch.tensor([alpha],dtype=torch.float32)),
                packed_smooth_words=logical.numel(), logical_smooth_range=[float(logical.min()),float(logical.max())])
    require(all(words(t)==hashes[key] for key,t in copied.items()),'Original checkpoint fields changed')
    return dict(exponents=list(EXPONENTS),layers=results,original_checkpoint_fields_sha256=hashes,
                checkpoint_sha256=provenance['native_checkpoint_sha256'],checkpoint_revision=provenance['native_checkpoint_revision'],
                path='Installed loader keeps the one-element CPU BF16 wtscale tensor on each module after popping its state_dict key. '
                     'The Python GEMM wrapper passes it to argument 23 with the compiled C++ float signature. All observed scalar values '
                     'are exactly representable in FP32. First fused GEMM uses raw post-GELU rank-down then zero shift and active packed '
                     'smooth, emitting signed FP4 codes, E4M3 scales and FP32 rank activations to the second GEMM. Its scalar alpha multiplies '
                     'the FP32 main accumulator before BF16 and bias/LoRA. Two text FF slices loaded on CPU; native launches intercepted.',
                checked_fused_gemm_calls=14,checked_ff2_gemm_calls=14,**sources)


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    print(json.dumps(check_path(),indent=2,allow_nan=False))
