"""One wide physical NVFP4 GEMM on shared QKV codes, microscales, and rank64 activations."""
from copy import deepcopy
from types import FunctionType, SimpleNamespace

import torch

from flux_lite_fused_layout import INPUTS, OUTPUTS, join_output, wordsha
from flux_lite_fused_protocol import OUT, read, require
import flux_lite_qkv_shared as shared


def fused_layer(mods, row):
    for name in INPUTS:
        require([wordsha(getattr(m, name)) for m in mods] == row['common'][name], 'Different deployed ' + name)
    if not row['eligible']:
        return None
    q = mods[0]
    require(all(len(set(row['common'][name])) == 1 for name in INPUTS), 'Incompatible shared quantities')
    merged = {}
    for key in OUTPUTS:
        wide = join_output(key, [getattr(m, key).detach() for m in mods])
        require(wordsha(wide) == row['packed_sha256'][key] and list(wide.shape) == row['wide_shapes'][key],
                'Different deployed wide parameter ' + key)
        merged[key] = wide
    return SimpleNamespace(**merged, wtscale=q.wtscale, out_features=q.out_features*3, torch_dtype=q.torch_dtype,
                           rank=q.rank, act_unsigned=q.act_unsigned)


def project_triple(x, group):
    mods, wide = group
    if wide is None:
        return shared.trio(x, *mods)
    common = shared.packed_input(x, mods[0])
    out = shared.project(wide, x, common)
    return out.split(mods[0].out_features, dim=-1)


def projections(attn, hidden_states, encoder_hidden_states=None):
    qkv = project_triple(hidden_states, attn._wide_qkv['to_q'])
    if encoder_hidden_states is None:
        return (*qkv, None, None, None)
    return (*qkv, *project_triple(encoder_hidden_states, attn._wide_qkv['add_q_proj']))


def processor_type():
    orig = shared.flux.FluxAttnProcessor.__call__
    require(orig.__code__.co_names.count('_get_qkv_projections') == 1 and orig.__closure__ is None and
            orig.__globals__['_get_qkv_projections'] is shared.flux._get_qkv_projections, 'Processor dispatch changed')
    call = FunctionType(orig.__code__, dict(orig.__globals__, _get_qkv_projections=projections),
                        orig.__name__, orig.__defaults__)
    call.__annotations__, call.__kwdefaults__ = orig.__annotations__, orig.__kwdefaults__
    return type('PackedFluxAttnProcessor', (shared.flux.FluxAttnProcessor,), {'__call__': call})


@torch.inference_mode()
def fork_pipeline(pipe):
    from diffusers import FluxPipeline
    model = shared.fork_transformer(pipe.transformer)
    impl = processor_type()
    for row in read(OUT / 'layout.json')['groups']:
        attn = model.get_submodule(row['attn'])
        mods = tuple(getattr(attn, name) for name in row['names'])
        if not hasattr(attn, '_wide_qkv'):
            require(not hasattr(pipe.transformer.get_submodule(row['attn']), '_wide_qkv'), 'Modified incumbent graph')
            attn._wide_qkv = {}
            processor = impl()
            processor.__dict__.update(vars(attn.processor))
            attn.set_processor(processor)
        attn._wide_qkv[row['names'][0]] = (mods, fused_layer(mods, row))
    fused = FluxPipeline(vae=pipe.vae, transformer=model, scheduler=deepcopy(pipe.scheduler), tokenizer=None,
                         tokenizer_2=None, text_encoder=None, text_encoder_2=None)
    fused.set_progress_bar_config(disable=True)
    return fused
