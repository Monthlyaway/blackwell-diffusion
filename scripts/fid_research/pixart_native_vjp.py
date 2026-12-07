"""Native PixArt forward, straight-through input Jacobian and two physical K/V gain VJPs."""
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

from safetensors import safe_open
import torch
from torch.autograd.function import once_differentiable

from blackwell_quant.native import NativeQuantLinear
from blackwell_quant.research.deterministic_down import analytic_offsets, unpack_hidden
from blackwell_quant.runtime import ROOT
from deepcompressor.backend.nunchaku.utils import NunchakuWeightPacker
from pixart_last_step_fit import CONFIG, STATE, read, sha_tensor
from pixart_last_step_paired2000 import objhash
from pixart_terminal_gradient import digest
from pixart_terminal_scale import E2M1, unpack_scales, unpack_weight
from pixart_text_kv_calibrate import LAYERS, OUT as FIT, load_calibration
from run_experiments import state_fingerprint


def physical_up(old, new, gain):
    """Same physical BF16 interpolation as the five-point native search."""
    return (old.double()+gain*(new.double()-old.double())).bfloat16().contiguous()


def effective(residual_original, down_physical, up):
    """BF16 dense surrogate in original input coordinates, one rounding after summing branches."""
    return (residual_original + up.float() @ down_physical.float()).bfloat16().contiguous()


def hidden_rows(packed, rows, lut):
    if (packed.dtype!=torch.float32 or packed.shape!=((rows+255)//256*256,32)
            or not packed.is_contiguous() or packed.device!=lut.device):
        raise ValueError("Unexpected physical rank32 hidden or native row padding")
    return unpack_hidden(packed,lut)[:rows].bfloat16().contiguous()


def up_vjp(dy, hidden):
    """Physical logical [out,32] gradient, with a straight-through BF16 output rounding."""
    go=dy.detach().reshape(-1,dy.shape[-1]).float()
    if hidden.shape!=(len(go),32) or hidden.dtype!=torch.bfloat16:
        raise ValueError("Native logical hidden does not align with the output gradient")
    return go.T @ hidden.float()


class _NativeFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gain, weight, direction, normal, native, lut):
        if x.dtype!=torch.bfloat16 or x.shape[-1]!=weight.shape[1] or x.ndim not in (2,3):
            raise ValueError("Native projection requires BF16 input with its registered logical width")
        h=None
        if gain is not None and ctx.needs_input_grad[1]:
            calls=[]
            quantize=native.quantize
            def observe(*args,**kwargs):
                result=quantize(*args,**kwargs)
                calls.append(result[2])
                return result
            with patch.object(native,"quantize",observe):
                y=normal(x)
            if len(calls)!=1:
                raise ValueError("Expected exactly one native quantize/down call")
            h=hidden_rows(calls[0],x.numel()//x.shape[-1],lut)
        else:
            y=normal(x)
        if y.shape!=(*x.shape[:-1],weight.shape[0]) or y.dtype!=torch.bfloat16:
            raise ValueError("Native output differs from its registered logical shape")
        ctx.save_for_backward(weight if ctx.needs_input_grad[0] else None,h,direction if h is not None else None)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        weight,h,direction=ctx.saved_tensors
        # No input activation, quantization code or native recomputation is needed here.
        # In particular, H is the actual down intermediate from THIS forward.
        dx=dy @ weight if weight is not None else None
        dg=None
        if h is not None:
            with torch.autocast(device_type=dy.device.type,enabled=False):
                dg=(up_vjp(dy,h)*direction).sum(dtype=torch.float32)
        return dx,dg,None,None,None,None,None


def compare_readback(layer, state, teacher_bias, expected_meta, name):
    """Validate packed buffers against the frozen original sources and decode this layer on CPU."""
    n=layer.native
    o,k=state["weight_shape"]
    md=expected_meta
    if ((layer.out_features,layer.in_features,layer.physical_out,layer.physical_in,layer.rank,layer.physical_rank)!=(o,k,o,k,32,32)
            or n.rank!=32 or n.precision!="nvfp4" or n.act_unsigned or n.proj_up.dtype!=torch.bfloat16
            or n.group_size!=16 or layer.outer!="unit" or layer.token_group!=1 or layer.permutation is not None or layer.spatial
            or (md["execution_kind"],md["physical_in"],md["physical_out"],md["in_features"],md["out_features"],
                md["physical_rank"],md["rank"],md["outer"],md["permutation"],md["spatial"])!=("native_nvfp4",k,o,k,o,32,32,"unit",False,False)
            or state["config"]["activation_outer"]!="unit" or state["config"]["activation_round_scale_first"]
            or state["config"]["spatial"] or state["permutation"] is not None or state["layer"]!=name
            or o%128 or k%128 or n.qweight.shape!=(o,k//2) or n.wscales.shape!=(k//16,o)):
        raise ValueError("Unsupported execution, shape or padding at "+name)
    def cpu(x):
        return x.detach().cpu().contiguous()
    packer=NunchakuWeightPacker(4)
    actual={key:cpu(getattr(n,key)) for key in ("qweight","wscales","wcscales","proj_down","proj_up","smooth_factor","smooth_factor_orig","bias")}
    smooth=state["smooth"].bfloat16().contiguous()
    u=state["up"].bfloat16().contiguous()
    a=float(state["global_scale"].item())
    if (not torch.all(smooth.isfinite() & (smooth>0)) or a!=float(n.wtscale)
            or a!=float(layer.weight_global_scale.item()) or not torch.equal(cpu(layer.smooth),smooth)
            or not torch.all(actual["wcscales"]==1)):
        raise ValueError("Outer/channel scales or logical smooth differ at "+name)
    down=packer.unpack_lowrank_weight(actual["proj_down"],down=True).contiguous()
    up=packer.unpack_lowrank_weight(actual["proj_up"],down=False).contiguous()
    logical_down=(state["down"].bfloat16().double()/smooth.double()).bfloat16()
    def vector(x):
        return packer.pack_scale(x.reshape(-1,1),group_size=-1).reshape(-1)
    expected_bias=torch.zeros(o,dtype=torch.bfloat16) if teacher_bias is None else teacher_bias.bfloat16().view(-1)
    if (not torch.equal(up,u) or not torch.equal(down,logical_down)
            or not torch.equal(actual["smooth_factor"].reshape(-1),vector(smooth))
            or not torch.equal(actual["smooth_factor_orig"].reshape(-1),vector(smooth))
            or not torch.equal(actual["bias"].reshape(-1),vector(expected_bias))):
        raise ValueError("BF16 physical bias, smooth, down or up differs at "+name)
    scales=unpack_scales(actual["wscales"])
    if not torch.equal(scales.view(torch.uint8),state["scales"].view(o,k//16).view(torch.uint8)):
        raise ValueError("Native E4M3 scale mismatch at "+name)
    codes=unpack_weight(actual["qweight"])
    nib=state["residual_nibbles"]
    symbolic=torch.stack((nib&15,nib>>4),-1).reshape(o,k)
    if not torch.equal(codes,torch.tensor(E2M1,dtype=torch.float32)[symbolic.long()]):
        raise ValueError("Native E2M1 weight codes differ at "+name)
    decoded=(codes.reshape(o,k//16,16)*(scales.float()*a).unsqueeze(-1)).reshape(o,k)
    # The original activation is smoothed only for the FP4 branch. The physical
    # down projection already contains BF16(BF16(down)/BF16(smooth)).
    res=decoded/smooth.float()
    proof=dict(widths=[k,o],rank=32,physical_hashes={k:sha_tensor(v) for k,v in actual.items()},
               global_scale=a,input_padding=layer.physical_in-k,output_padding=layer.physical_out-o)
    return res,down,up,proof


class NativePixArtVJP:
    """Construct once on a frozen transformer immediately after replace_layers(..., 'native').

    with ops.at(gains) installs rounded physical BF16 up weights at FP32 [K,V]
    gains for both no_grad capture and grad-enabled step replay. No-grad calls
    run the unmodified layer directly. The caller owns the denoiser tape.
    """
    @torch.no_grad()
    def __init__(self, transformer):
        self.layers={name:mod for name,mod in transformer.named_modules() if isinstance(mod,NativeQuantLinear)}
        spec=read(CONFIG)
        meta=read(CONFIG.with_name("layer_metadata.json"))
        fit=read(FIT/"protocol.json")
        done=read(FIT/"completion.json")
        if (len(self.layers)!=280 or set(self.layers)!=set(meta) or set(LAYERS)!={k for k in self.layers if k.endswith((".attn2.to_k",".attn2.to_v"))}
                or state_fingerprint(STATE)!=spec["state_fingerprint"] or fit["state"]!=spec["state_fingerprint"]
                or not all((STATE/(key+".pt")).is_file() for key in self.layers)
                or done["status"]!="measured" or done["native_layer_count"]!=56 or done["diagnostic_count"]!=60
                or any(done[k]!=digest(FIT/v) for k,v in (
                    ("protocol_sha256","protocol.json"),("fit_sha256","fit.json"),("checkpoint_sha256","weights.safetensors"),
                    ("native_contract_sha256","native_contract.json")))):
            raise ValueError("Expected the registered PixArt 280-layer SVD32 and measured 56-layer text calibration")
        self.device=next(iter(self.layers.values())).native.proj_up.device
        self.lut=analytic_offsets().to(self.device).long()
        self.baseline={}
        self.kv={}
        self._active=False
        self._key=None
        self._bank={}
        calibrated=load_calibration()
        teacher=ROOT/"artifacts/models/pixart/transformer/diffusion_pytorch_model.safetensors"
        if digest(teacher)!=fit["teacher_sha256"]:
            raise ValueError("Teacher identity differs")
        proofs={}
        with safe_open(teacher,framework="pt") as original:
            keys=set(original.keys())
            for name,layer in self.layers.items():
                if layer.native.proj_up.device!=self.device or any(p.requires_grad for p in layer.parameters()):
                    raise ValueError("Expected one device and frozen native parameters at "+name)
                path=STATE/(name+".pt")
                state=torch.load(path,mmap=True,map_location="cpu",weights_only=True)
                bias=original.get_tensor(name+".bias") if name+".bias" in keys else None
                res,down,up,proof=compare_readback(layer,state,bias,meta[name],name)
                self.baseline[name]=effective(res,down,up).to(self.device)
                proof.update(state_sha256=digest(path),effective_sha256=sha_tensor(self.baseline[name].cpu()))
                proofs[name]=proof
                if name in calibrated:
                    old,new=calibrated[name]
                    if not torch.equal(old,up) or digest(path)!=fit["state_layer_hashes"][name]:
                        raise ValueError("Frozen K/V gain direction starts from a different projection at "+name)
                    direction=(new.float()-old.float()).to(self.device)
                    self.kv[name]=(res,down,old,new,direction,int(name.endswith("to_v")),layer.native.proj_up.detach().clone())
        self.proof=dict(layer_count=len(self.layers),kv_count=len(self.kv),layers=proofs,model_sha256=digest(teacher),
            state_fingerprint=spec["state_fingerprint"],kv_calibration_sha256=digest(FIT/"completion.json"),
            source_sha256=digest(Path(__file__)),packed_baseline_sha256=objhash({k:v["physical_hashes"] for k,v in proofs.items()}),
            backward="Activation and output quantization/rounding use STE. dX=dY @ BF16(Wfp4/smooth + Uphysical @ Dphysical), "
                     "BF16 dense GEMM. dGain=sum((dY.float().T @ BF16(Hactual).float()) * (U1.float()-U0.float())) in FP32. "
                     "Gains in [K,V] order. Hactual comes from the same forward CUDA call. We do not differentiate "
                     "round-to-BF16 of U(g); its true derivative as a discrete function is zero almost everywhere.")

    @torch.no_grad()
    def _prepare(self,gains):
        numbers=tuple(gains.detach().cpu().tolist())
        if self._key==numbers:
            return
        bank={}
        packer=NunchakuWeightPacker(4)
        for name,(res,down,old,new,_,axis,_) in self.kv.items():
            w=physical_up(old,new,numbers[axis])
            bank[name]=(packer.pack_lowrank_weight(w,down=False).to(self.device),
                        self.baseline[name] if numbers[axis]==0 else effective(res,down,w).to(self.device))
        self._key,self._bank=numbers,bank

    @contextmanager
    def at(self,gains):
        if (self._active or gains.dtype!=torch.float32 or gains.shape!=(2,) or gains.device!=self.device
                or not bool(torch.isfinite(gains.detach()).all())):
            raise ValueError("Expected non-overlapping use with finite FP32 [K,V] gains on the transformer's device")
        self._prepare(gains)
        self._active=True
        try:
            with ExitStack() as stack:
                for name,layer in self.layers.items():
                    normal=layer.forward
                    if name in self.kv:
                        _,_,_,_,direction,axis,original_packed=self.kv[name]
                        packed,weight=self._bank[name]
                        parameter=layer.native.proj_up
                        if not torch.equal(parameter,original_packed):
                            raise ValueError("Restore original SVD32 before enabling VJP at "+name)
                        stack.callback(parameter.detach().copy_,original_packed)
                        parameter.detach().copy_(packed)
                    else:
                        weight,direction,axis=self.baseline[name],None,None
                    def forward(x,_normal=normal,_native=layer.native,_w=weight,_d=direction,_axis=axis):
                        if not torch.is_grad_enabled():
                            return _normal(x)
                        if _axis is None and not x.requires_grad:
                            return _normal(x)
                        g=None if _axis is None else gains[_axis]
                        return _NativeFunction.apply(x,g,_w,_d,_normal,_native,self.lut)
                    stack.enter_context(patch.object(layer,"forward",forward))
                yield self
        finally:
            self._active=False
