"""Opt-in deterministic rank32 down projection for the native SANA NVFP4 runtime.

The original Nunchaku call still computes its packed FP4 codes, E4M3 scales and
FP32 low-rank intermediate. We overwrite only the last buffer using one fixed
K-ordered BF16 tensor-core product per output tile (no split-K or atomics).
Nunchaku's original FP4 GEMM and up projection then consume the same layout.
"""
from contextlib import contextmanager, ExitStack
import hashlib
from unittest.mock import patch

import torch
import triton
import triton.language as tl


@triton.jit
def _project(X, W, LUT, Y, M: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    ranks = tl.arange(0, 32)
    k = tl.arange(0, BK)
    acc = tl.full((BM, 32), 0, tl.float32)
    for block in range(tl.cdiv(K, BK)):
        kk = block * BK + k
        x = tl.load(X + rows[:, None] * K + kk[None, :], mask=(rows[:, None] < M) & (kk[None, :] < K), other=0.)
        w = tl.load(W + kk[:, None] * 32 + ranks[None, :], mask=kk[:, None] < K, other=0.)
        acc = tl.dot(x, w, acc, out_dtype=tl.float32)
    # The same measured permutation repeats every 256 physical rows. Launch all
    # padded rows so the native layout's tail is exactly zero without prefill.
    indices = tl.load(LUT + (rows[:, None] % 256) * 32 + ranks[None, :])
    tl.store(Y + (rows[:, None] // 256) * 8192 + indices, acc)


def packed_projection(x, dense_kr, lut, out):
    if (x.dtype != torch.bfloat16 or dense_kr.dtype != torch.bfloat16 or out.dtype != torch.float32
            or x.ndim != 2 or dense_kr.shape != (x.shape[1],32) or lut.shape != (8192,)
            or not x.is_contiguous() or not dense_kr.is_contiguous() or not out.is_contiguous()
            or lut.dtype != torch.int32 or not x.is_cuda or x.device != dense_kr.device or x.device != lut.device
            or x.device != out.device or out.shape != (triton.cdiv(len(x),256)*256,32)):
        raise ValueError('Expected Nunchaku BF16 contiguous input and FP32 padded rank32 output')
    _project[(out.shape[0]//16,)](x,dense_kr,lut,out,len(x),x.shape[1],BM=16,BK=64,num_warps=4)
    return out


def analytic_offsets():
    """Logical flat (row,rank) -> physical FP32 offset within a 256x32 tile.

    Nunchaku lora.cuh arranges rank16 tiles, 8 warps, 2 row16 tiles, 8
    accumulator registers and 32 lanes. Each m16n8k16 accumulator has two
    adjacent columns per lane, rows 0–7/8–15 in register pairs; the second
    four registers represent the second m16n8 operation (columns 8–15).
    """
    m = torch.arange(256)[:,None]
    r = torch.arange(32)[None,:]
    register = 4*(r%16//8) + 2*(m%16//8) + r%2
    lane = 4*(m%8) + (r%8)//2
    return (((((r//16)*8 + m//32)*2 + (m%32)//16)*8 + register)*32 + lane).flatten().int()


def invert_labels(packed):
    values = packed.detach().flatten().cpu()
    labels = values.long()
    if (values.numel() != 8192 or not torch.equal(values, labels.float())
            or not torch.equal(labels.sort().values, torch.arange(8192))):
        raise ValueError('Native label output is not a 256x32 permutation')
    return labels.argsort().int()


def unpack_hidden(packed,lut):
    return packed.reshape(-1,8192).index_select(1,lut.long()).reshape(-1,32)


@torch.inference_mode()
def validate_layout(device='cuda'):
    from deepcompressor.backend.nunchaku.utils import NunchakuWeightPacker
    from nunchaku.ops.quantize import svdq_quantize_w4a4_act_fuse_lora_cuda
    if torch.cuda.get_device_capability(device) != (12,0):raise ValueError('Expected SM120 for this layout check')
    packer = NunchakuWeightPacker(4)
    channels = 256
    w = torch.zeros((32,channels),dtype=torch.bfloat16,device=device)
    w[:,0]=32;w[:,1]=torch.arange(32,device=device);w[:,2]=8192
    packed_w = packer.pack_lowrank_weight(w,down=True)
    dense = packer.unpack_lowrank_weight(packed_w,down=True).T.contiguous()
    if not torch.equal(w.T,dense):raise ValueError('Nunchaku down weight packing did not round-trip')
    smooth = torch.ones(channels,dtype=torch.bfloat16,device=device)
    def native(x, weight):
        return svdq_quantize_w4a4_act_fuse_lora_cuda(x,lora_down=weight,smooth=smooth,fp4=True,pad_size=256)[2]
    def labeled(m):
        x=torch.zeros((m,channels),device=device,dtype=torch.bfloat16)
        rows=torch.arange(m,device=device)
        x[:,0]=(rows%256).bfloat16();x[:,1]=1;x[:,2]=(rows//256).bfloat16()
        return x
    tile=native(labeled(256),packed_w)
    mapping=invert_labels(tile)
    lut=mapping.to(device)
    shape_checks=[]
    for m in (1,255,256,257,511,512,549):
        x=labeled(m)
        packed=native(x,packed_w)
        actual=unpack_hidden(packed,lut)
        expected=torch.zeros_like(actual)
        expected[:m]=torch.arange(m*32,device=device,dtype=torch.float32).view(m,32)
        if not torch.equal(actual,expected):raise ValueError(f'Wrong native label mapping for {m} logical rows')
        generated=packed_projection(x,dense,lut,torch.empty_like(packed))
        if not torch.equal(generated,packed):raise ValueError(f'Triton output layout differs from native labels for {m} rows')
        shape_checks.append(m)
    # Realistic smooth/weight data: compare FP32 outputs on general products,
    # including K reduced across several official 128-channel native blocks.
    generator=torch.Generator(device=device).manual_seed(271828)
    k=2304
    x=torch.randn((517,k),generator=generator,device=device,dtype=torch.bfloat16)
    w=torch.randn((32,k),generator=generator,device=device,dtype=torch.bfloat16)*.03
    smooth=(torch.rand(k,generator=generator,device=device)+.5).bfloat16()
    packed_w=packer.pack_lowrank_weight(w,down=True)
    dense=packer.unpack_lowrank_weight(packed_w,down=True).T.contiguous()
    original=native(x,packed_w)
    first=packed_projection(x,dense,lut,torch.empty_like(original))
    second=packed_projection(x,dense,lut,torch.empty_like(original))
    if not torch.equal(first.view(torch.int32),second.view(torch.int32)):
        raise ValueError('Repeated Triton rank32 product changed')
    expected=x.double() @ dense.double()
    def metrics(values):
        delta=unpack_hidden(values,lut)[:len(x)].double()-expected
        return dict(relative_l2=float(delta.norm()/expected.norm()), max_abs=float(delta.abs().max()))
    triton_error,native_error=metrics(first),metrics(original)
    if max(native_error['relative_l2'],triton_error['relative_l2'])>3e-4:
        raise ValueError(f'Large down-projection error against BF16-input FP64 reference: {triton_error}, {native_error}')
    return lut,dict(layout_sha256=hashlib.sha256(mapping.numpy().tobytes()).hexdigest(),
                    analytic_offsets_equal_empirical=torch.equal(mapping,analytic_offsets()), layout_elements=len(mapping),
                    exact_labeled_row_counts=shape_checks, random_input=[517,k], native_vs_fp64=native_error,
                    triton_vs_fp64=triton_error, repeated_triton_bit_exact=True, torch=str(torch.__version__),
                    triton=triton.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device))


class DeterministicDown:
    """Build once after native SVD installation; toggle with ``with ctrl.enabled():``.

    Existing up-factor gain edits are independent. Mutating the packed down
    weights or moving the transformer after construction requires a new control.
    """
    @torch.inference_mode()
    def __init__(self,transformer):
        from deepcompressor.backend.nunchaku.utils import NunchakuWeightPacker
        from nunchaku.models.linear import SVDQW4A4Linear
        cores={n:m for n,m in transformer.named_modules() if isinstance(m,SVDQW4A4Linear)}
        if len(cores)!=200 or any(m.precision!='nvfp4' or m.rank!=32 or m.proj_down.dtype!=torch.bfloat16 for m in cores.values()):
            raise ValueError('Expected 200 SANA BF16-rank32 native NVFP4 projection modules')
        self.lut,self.validation=validate_layout(next(iter(cores.values())).proj_down.device)
        packer=NunchakuWeightPacker(4)
        self.modules=[(m,packer.unpack_lowrank_weight(m.proj_down.detach(),down=True).T.contiguous()) for m in cores.values()]
        self.validation['layers']=len(self.modules)
        self.validation['extra_dense_weight_bytes']=sum(w.numel()*w.element_size() for m,w in self.modules)
        self.active=False

    @contextmanager
    def enabled(self):
        if self.active:raise RuntimeError('Control already installed on this object')
        self.active=True
        try:
            with ExitStack() as stack:
                for core,dense in self.modules:
                    original=core.quantize
                    def quantize(x,pad_size=256,_original=original,_dense=dense):
                        if pad_size!=256:raise ValueError('Expected official 256-row padding')
                        codes,scales,hidden=_original(x,pad_size=pad_size)
                        return codes,scales,packed_projection(x,_dense,self.lut,hidden)
                    stack.enter_context(patch.object(core,'quantize',quantize))
                yield self
        finally:
            self.active=False
