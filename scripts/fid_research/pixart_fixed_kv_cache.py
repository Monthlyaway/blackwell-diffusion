"""Request-local inference cache for PixArt-Σ static native cross-attention K/V."""
from contextlib import contextmanager,ExitStack
from unittest.mock import patch

import torch


class CacheContractError(ValueError):
    pass


def same_bits(x,y):
    return (x.device==y.device and x.shape==y.shape and x.dtype==y.dtype
            and torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8)))


def weight_versions(module):
    # The target native parameters are loaded once outside inference mode by the supported pipeline.
    values=tuple(module.parameters())+tuple(module.buffers())
    if any(p.is_inference() for p in values):
        raise CacheContractError("Unversioned native parameter cannot be validated for request-local reuse")
    return tuple((id(p),p._version) for p in values)


class StaticKVRequest:
    """Only usable while the caller runs one frozen ordinary pipeline call under fixed native down."""
    def __init__(self, transformer, modules, control, steps=20):
        self.transformer=transformer
        self.modules=modules
        self.control=control
        self.steps=steps
        self.active=False

    @contextmanager
    def on(self, mode):
        if mode not in ("audit","cached") or self.active or not self.control.active:
            raise CacheContractError("Require one non-overlapping request with fixed native down")
        if not torch.is_inference_mode_enabled() or self.transformer.training:
            raise CacheContractError("Text projection cache requires frozen inference")
        entries={}
        retained_storages=set()
        raw_inputs=[]
        raw_copies=[]
        count={n:0 for n in self.modules}
        bad_inputs={n:0 for n in self.modules}
        report=dict(mode=mode,steps=0,calls=count,physical_evaluations=0,hits=0,retained_output_bytes=0,
                    logical_output_bytes=0,raw_guard_bytes=0,first_inputs_compared=0,unequal_projected_inputs=bad_inputs)
        self.active=True
        try:
            with ExitStack() as stack:
                if any(p.requires_grad for m in self.modules.values() for p in m.parameters()):
                    raise CacheContractError("Native static K/V weights must be frozen")
                def capture_step(_mod,_args,kwargs):
                    raw=tuple(kwargs[k] for k in ("encoder_hidden_states","encoder_attention_mask"))
                    if not raw_inputs:
                        raw_inputs.extend(raw)
                        raw_copies.extend(x.detach().clone() for x in raw)
                        report["raw_guard_bytes"]=sum(x.numel()*x.element_size() for x in raw_copies)
                    elif (any(x is not y for x,y in zip(raw,raw_inputs,strict=True))
                          or any(not same_bits(x,copy) for x,copy in zip(raw,raw_copies,strict=True))):
                        raise CacheContractError("Conditioning object or values changed inside one generation")
                    report["steps"]+=1
                stack.enter_context(self.transformer.register_forward_pre_hook(capture_step,with_kwargs=True))
                for name,layer in self.modules.items():
                    original=layer.forward
                    def forward(x,_name=name,_layer=layer,_original=original):
                        if not torch.is_inference_mode_enabled() or not self.control.active:
                            raise CacheContractError("Static K/V cache used outside deterministic inference")
                        count[_name]+=1
                        if count[_name]!=report["steps"]:
                            raise CacheContractError("Each selected projection must run once per denoising step")
                        state=weight_versions(_layer)
                        if _name in entries:
                            saved,initial,shape,dtype,device,first_state=entries[_name]
                            if state!=first_state or shape!=x.shape or dtype!=x.dtype or device!=x.device:
                                raise CacheContractError("Native weights or text projection layout changed within request")
                            if mode=="cached":
                                report["hits"]+=1
                                return saved
                            report["first_inputs_compared"]+=1
                            if not same_bits(initial,x):
                                bad_inputs[_name]+=1
                        y=_original(x)
                        report["physical_evaluations"]+=1
                        if _name not in entries:
                            if y.shape!=x.shape or y.dtype!=x.dtype or y.device!=x.device:
                                raise CacheContractError("Native K/V output shape or dtype changed")
                            if mode=="cached":
                                storage=y.untyped_storage()
                                report["logical_output_bytes"]+=y.numel()*y.element_size()
                                if storage.data_ptr() not in retained_storages:
                                    retained_storages.add(storage.data_ptr())
                                    report["retained_output_bytes"]+=storage.nbytes()
                            entries[_name]=(y if mode=="cached" else None, x.detach().clone() if mode=="audit" else None,
                                           x.shape,x.dtype,x.device,state)
                        return y
                    stack.enter_context(patch.object(layer,"forward",forward))
                yield report
                if report["steps"]!=self.steps or any(c!=self.steps for c in count.values()):
                    raise CacheContractError("Incomplete native K/V trajectory")
        finally:
            entries.clear()
            retained_storages.clear()
            raw_inputs.clear()
            raw_copies.clear()
            self.active=False


def native_cache(pipe,control):
    from nunchaku.models.linear import SVDQW4A4Linear
    import pixart_kv_fid_search as grid
    model=pipe.transformer
    if (type(pipe).__name__!="PixArtSigmaPipeline" or type(model).__name__!="PixArtTransformer2DModel"
            or len(model.transformer_blocks)!=28 or model.training or any(p.requires_grad for p in model.parameters())):
        raise CacheContractError("Expected frozen 28-block PixArt-Σ NVIDIA model")
    modules={n:model.get_submodule(n) for n in grid.KV}
    for block in model.transformer_blocks:
        if (getattr(block.attn2,"norm_cross",None) or type(block.attn2.processor).__name__ not in ("AttnProcessor2_0","AttnProcessor")):
            raise CacheContractError("Unsupported text attention processor or conditioning normalization")
    if (len(set(map(id,modules.values())))!=56 or any(not isinstance(m.native,SVDQW4A4Linear)
            or m.native.precision!="nvfp4" or m.native.rank!=32 for m in modules.values())):
        raise CacheContractError("Expected exact 56 native rank-32 cross-attention K/V modules")
    return StaticKVRequest(model,modules,control,20)
