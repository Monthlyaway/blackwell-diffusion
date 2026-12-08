"""Native NVFP4 QKV with a single invocation-local fused quantize/DOWN and three unchanged GEMMs."""
from copy import copy, deepcopy
from pathlib import Path
from types import FunctionType

import torch
from flux_lite_qkv_protocol import OUT, digest, read, require
from flux_lite_kernel import offline

offline()
from diffusers.models.transformers import transformer_flux as flux
from diffusers.quantizers.nunchaku import utils as native


def packed_input(x, q):
    flat = x.reshape(-1, x.shape[-1])
    rows, width = flat.shape
    pad = (rows+255)//256*256
    codes = torch.empty(pad, width//2, dtype=torch.uint8, device=x.device)
    scales = torch.empty(width//16, pad, dtype=torch.float8_e4m3fn, device=x.device)
    rank = torch.empty(pad, q.rank, dtype=torch.float32, device=x.device)
    native.ops.quantize_w4a4_act_fuse_lora(flat, codes, scales, q.proj_down, rank, q.smooth_factor, False, True)
    return codes, scales, rank


def project(layer, x, common):
    codes, scales, rank = common
    out = torch.empty(x.numel()//x.shape[-1], layer.out_features, dtype=layer.torch_dtype, device=x.device)
    native._gemm_w4a4(codes, layer.qweight, out, scales, layer.wscales, rank, layer.proj_up, layer.bias,
                      layer.act_unsigned, [1.0]*((layer.rank+15)//16), True, layer.wtscale, layer.wcscales)
    return out.reshape(*x.shape[:-1], layer.out_features)


def trio(x, q, k, v):
    # All consumers use these local tensors on the calling stream. Nothing survives the group.
    common = packed_input(x, q)
    return project(q, x, common), project(k, x, common), project(v, x, common)


def shared_projections(attn, hidden_states, encoder_hidden_states=None):
    qkv = trio(hidden_states, attn.to_q, attn.to_k, attn.to_v)
    if encoder_hidden_states is None:
        return (*qkv, None, None, None)
    return (*qkv, *trio(encoder_hidden_states, attn.add_q_proj, attn.add_k_proj, attn.add_v_proj))


def shared_processor_type():
    # Reuse the installed processor verbatim. Only its private global projection helper changes.
    orig = flux.FluxAttnProcessor.__call__
    require(orig.__code__.co_names.count('_get_qkv_projections') == 1 and orig.__closure__ is None
            and orig.__globals__['_get_qkv_projections'] is flux._get_qkv_projections, 'Different processor dispatch')
    variables = dict(orig.__globals__, _get_qkv_projections=shared_projections)
    call = FunctionType(orig.__code__, variables, orig.__name__, orig.__defaults__)
    call.__kwdefaults__ = orig.__kwdefaults__
    call.__annotations__ = orig.__annotations__
    return type('SharedFluxAttnProcessor', (flux.FluxAttnProcessor,), {'__call__':call})


def branch_fork(layer):
    new = copy(layer)
    new._modules = layer._modules.copy()
    return new


def validate_triplet(attn, row):
    mods = [getattr(attn, n) for n in row['names']]
    for layer in mods:
        require(type(layer) is native.SVDQW4A4Linear and layer.precision == 'nvfp4'
                and (layer.group_size,layer.rank,layer.in_features,layer.out_features)==(16,64,3072,3072)
                and layer.torch_dtype == torch.bfloat16 and layer.act_unsigned is False
                and layer.qweight.dtype == torch.int8 and layer.wscales.dtype == torch.float8_e4m3fn
                and all(t.dtype == torch.bfloat16 for t in (layer.proj_down, layer.proj_up, layer.smooth_factor,
                         layer.bias, layer.wtscale, layer.wcscales))
                and not layer.training and not layer._forward_hooks and not layer._forward_pre_hooks,
                'Unsupported native projection layout or hook')
    for key in ('proj_down','smooth_factor'):
        base = getattr(mods[0], key)
        import hashlib
        sha = hashlib.sha256(base.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()
        require(sha == row['common'][key] and all(torch.equal(getattr(m, key), base) for m in mods[1:]),
                'Physical shared input parameter differs: '+key)


def fork_transformer(original):
    receiver = shared_processor_type()
    model = branch_fork(original)
    for group in ('transformer_blocks','single_transformer_blocks'):
        blocks = getattr(original, group)
        copied = branch_fork(blocks)
        setattr(model, group, copied)
        for i, block in enumerate(blocks):
            new = branch_fork(block)
            copied[i] = new
            attn = new.attn = branch_fork(block.attn)
            proc = attn.processor
            require(type(proc) is flux.FluxAttnProcessor and not attn.fused_projections
                    and not isinstance(proc, torch.nn.Module), 'Unsupported attention processor')
            shared = receiver()
            shared.__dict__.update(vars(proc))
            attn.set_processor(shared)
            require(type(block.attn.processor) is flux.FluxAttnProcessor, 'Mutated public baseline')
    require(all(a is b for a,b in zip(original.parameters(), model.parameters(), strict=True)), 'Cloned model weights')
    return model


def fork_pipeline(pipe):
    from diffusers import FluxPipeline

    require(torch.cuda.current_stream() == torch.cuda.default_stream(), 'Native kernels require the measured default stream')
    impl = read(OUT/'implementation.json')
    require(digest(Path(flux.__file__)) == impl['runtime_sources']['transformer_flux.py'], 'Changed attention source')
    original = pipe.transformer
    audits = read(OUT/'input_audit.json')['groups']
    for row in audits:
        validate_triplet(original.get_submodule(row['attn']), row)
    model = fork_transformer(original)
    shared = FluxPipeline(vae=pipe.vae, transformer=model, scheduler=deepcopy(pipe.scheduler),
                          tokenizer=None, tokenizer_2=None, text_encoder=None, text_encoder_2=None)
    shared.set_progress_bar_config(disable=True)
    return shared
