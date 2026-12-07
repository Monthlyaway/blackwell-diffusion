"""Standalone SM120a NVFP4 quantize/LoRA-down launch on the caller's PyTorch CUDA stream."""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

import torch


DEFAULT_LIBRARY = Path(__file__).resolve().parents[3]/'artifacts/software/pixart_lattice_down/libpixart_lattice_down.so'
RANK = 32


@lru_cache(maxsize=None)
def _load_kernel(library):
    # Keeping the function object cached also retains its CDLL for pending asynchronous calls.
    fn = ctypes.CDLL(str(Path(library).resolve(strict=True))).bw_lattice_down
    fn.argtypes = [ctypes.c_void_p]*6 + [ctypes.c_int]*5 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


def _geometry(m, k):
    if m <= 0 or k <= 0 or k % 4:
        raise ValueError('Expected positive M and K, with K divisible by the four-BF16 native load size')
    padded_m = (m+255)//256*256
    padded_k = (k+127)//128*128
    if padded_k//128 > 65535 or padded_m*padded_k > 2**31-1 or padded_m*RANK > 2**31-1:
        raise ValueError('Dimensions exceed the native CUDA grid or signed 32-bit kernel index range')
    return padded_m, padded_k


def _buffer(name, value, device, dtype, shape, alignment):
    if not isinstance(value,torch.Tensor) or value.device != device or value.dtype != dtype:
        raise ValueError(f'{name} must be a {dtype} tensor on {device}')
    if (value.layout != torch.strided or tuple(value.shape) != shape or not value.is_contiguous()
            or value.is_conj() or value.is_neg()):
        raise ValueError(f'{name} must have contiguous unmodified native layout {shape}')
    ptr = value.data_ptr()
    nbytes = value.numel()*value.element_size()
    offset = value.storage_offset()*value.element_size()
    if not ptr or ptr % alignment or offset+nbytes > value.untyped_storage().nbytes():
        raise ValueError(f'{name} requires {nbytes} accessible bytes and {alignment}-byte pointer alignment')
    return ptr,ptr+nbytes


def quantize_lattice_down(x, lora_down, smooth=None, *, lattice=False, matched_up=None,
                          output=None, oscales=None, lora_act=None, library=DEFAULT_LIBRARY):
    """Quantize a contiguous BF16 [M,K] and return Nunchaku's packed (codes, scales, rank32 activations).

    In lattice mode, supplying matched_up explicitly confirms that the packed DOWN and UP already carry
    the calibrated reciprocal gauge. Only DOWN is passed to this kernel. The caller must use that UP in the
    following native GEMM. Buffers may be supplied for reuse. Synchronize dependencies between different
    streams as with other PyTorch CUDA ops. The launch and device-side rank-output zeroing are asynchronous.
    """
    if type(lattice) is not bool:
        raise TypeError('lattice must be a bool')
    if lattice and matched_up is None:
        raise ValueError('Lattice mode requires the pre-gauged DOWN and its explicitly confirmed matched_up')
    if not isinstance(x,torch.Tensor) or x.device.type != 'cuda' or x.ndim != 2:
        raise ValueError('x must be a two-dimensional CUDA tensor')
    device = x.device
    m,k = x.shape
    padded_m,padded_k = _geometry(m,k)
    reads = [_buffer('x',x,device,torch.bfloat16,(m,k),8),
             _buffer('lora_down',lora_down,device,torch.bfloat16,(padded_k,RANK),16)]
    if smooth is not None:
        reads.append(_buffer('smooth',smooth,device,torch.bfloat16,(padded_k,),8))
    if matched_up is not None:
        if not isinstance(matched_up,torch.Tensor) or matched_up.ndim!=2 or matched_up.shape[0]<=0 or matched_up.shape[0]%128:
            raise ValueError('matched_up must have the native padded [N,32] layout, with N divisible by 128')
        reads.append(_buffer('matched_up',matched_up,device,torch.bfloat16,(matched_up.shape[0],RANK),16))
    if torch.cuda.get_device_capability(device) != (12,0):
        raise ValueError('This standalone CUDA binary requires compute capability 12.0 (SM120a)')
    fn = _load_kernel(library)
    outputs = []
    writes = []
    for name,buf,dtype,shape,alignment in (
        ('output',output,torch.uint8,(padded_m,padded_k//2),16),
        ('oscales',oscales,torch.float8_e4m3fn,(padded_k//16,padded_m),4),
        ('lora_act',lora_act,torch.float32,(padded_m,RANK),4),
    ):
        if buf is None:
            buf = torch.empty(shape,dtype=dtype,device=device)
        lo,hi = _buffer(name,buf,device,dtype,shape,alignment)
        if any(lo < end and start < hi for start,end in (*reads,*writes)):
            raise ValueError(f'{name} overlaps another live kernel buffer')
        writes.append((lo,hi))
        outputs.append(buf)
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device)
        # The caching allocator must keep foreign-stream allocations alive until the raw CUDA launch completes.
        for tensor in (x,lora_down,smooth,*outputs):
            if tensor is not None:
                tensor.record_stream(stream)
        status = fn(reads[0][0],writes[0][0],writes[1][0],reads[1][0],writes[2][0],
                    smooth.data_ptr() if smooth is not None else None,m,k,padded_m,padded_k,int(lattice),stream.cuda_stream)
    if status:
        raise RuntimeError(f'bw_lattice_down returned CUDA error {status}')
    return tuple(outputs)


def make_quantize(layer, *, lattice=False, matched_down=None, matched_up=None, library=DEFAULT_LIBRARY):
    """Return a local (x, pad_size=256) callable for the given native core; leaves the module unchanged.

    Accepts NativeQuantLinear (its Nunchaku core is .native) or that SVDQW4A4Linear core. For a gauged arm
    pass matched_down=core.proj_down and matched_up=core.proj_up after installing the calibrated weights.
    The confirmation applies to these resident objects. Build a fresh callable if their gauge changes.
    """
    if type(lattice) is not bool:
        raise TypeError('lattice must be a bool')
    core = getattr(layer,'native',layer)
    if core is not layer and (layer.rank != RANK or layer.outer != 'unit' or layer.spatial):
        raise ValueError('Expected a rank32 unit-scale NativeQuantLinear with ordinary activation quantization')
    if core.precision != 'nvfp4' or core.rank != RANK or core.torch_dtype != torch.bfloat16:
        raise ValueError('Expected a BF16 Nunchaku NVFP4 core of rank 32')
    if (core.in_features<=0 or core.in_features%128 or core.out_features<=0 or core.out_features%128
            or core.proj_down.shape!=(core.in_features,RANK) or core.proj_up.shape!=(core.out_features,RANK)):
        raise ValueError('Packed native rank32 DOWN/UP must match the physical core dimensions')
    if lattice and (matched_down is not core.proj_down or matched_up is not core.proj_up):
        raise ValueError('Confirm both installed pre-gauged weights with matched_down and matched_up')

    def identity(tensor):
        # Inference tensors have no version counter. Their caller owns consistency of in-place writes.
        return tensor.data_ptr(), None if tensor.is_inference() else tensor._version

    confirmed = (identity(matched_down),identity(matched_up)) if lattice else None

    def quantize(x,pad_size=256):
        if pad_size!=256 or x.ndim!=2 or x.shape[1]!=core.in_features:
            raise ValueError('Native quantize expects 2D physical input channels and pad_size=256')
        if lattice and (matched_down is not core.proj_down or matched_up is not core.proj_up
                        or confirmed != (identity(core.proj_down),identity(core.proj_up))):
            raise ValueError('Confirmed gauged weights changed on the native core')
        return quantize_lattice_down(x,core.proj_down,core.smooth_factor,lattice=lattice,
                                     matched_up=matched_up if lattice else None,library=library)
    return quantize
