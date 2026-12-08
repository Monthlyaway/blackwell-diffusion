"""Use the stored group-16 E4M3 microscale when encoding Nunchaku BF16 activations."""
import ctypes
from functools import lru_cache
from pathlib import Path

import torch

from blackwell_quant.native import NativeQuantLinear
from blackwell_quant.research.lattice_down import _buffer, _geometry


DEFAULT_LIBRARY = Path(__file__).resolve().parents[3] / 'artifacts/software/pixart_stored_scale/libpixart_stored_scale.so'
MISSING = object()
MODES = ('wheel', 'plain', 'recode')


@lru_cache(maxsize=None)
def _load(library):
    fn = ctypes.CDLL(str(Path(library).resolve(strict=True))).bw_stored_scale
    fn.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


def _check_core(module):
    if module.precision != 'nvfp4' or module.rank != 32 or module.torch_dtype != torch.bfloat16:
        raise ValueError('Expected native BF16 NVFP4 rank32')
    k, n = module.in_features, module.out_features
    if (min(k,n) <= 0 or k % 128 or n % 128 or tuple(module.proj_down.shape) != (k,32)
            or tuple(module.proj_up.shape) != (n,32) or tuple(module.smooth_factor.shape) != (k,)):
        raise ValueError('Invalid native packed channel, smoothing or rank geometry')


def quantize(x, module, *, recode=True, library=DEFAULT_LIBRARY):
    """Return packed E2M1, packed E4M3, and native FP32 rank activations on the current CUDA stream."""
    if type(recode) is not bool:
        raise TypeError('recode must be a bool')
    _check_core(module)
    if not isinstance(x,torch.Tensor) or x.device.type != 'cuda' or x.ndim != 2 or x.shape[1] != module.in_features:
        raise ValueError('Expected contiguous CUDA [tokens, physical input channels]')
    device = x.device
    if torch.cuda.get_device_capability(device) != (12,0):
        raise ValueError('The standalone encoder requires compute capability 12.0')
    m,k = x.shape
    pm,pk = _geometry(m,k)
    down, smooth = module.proj_down, module.smooth_factor
    x_ptr,_ = _buffer('x', x, device, torch.bfloat16, (m,k), 8)
    down_ptr,_ = _buffer('proj_down', down, device, torch.bfloat16, (pk,32), 16)
    smooth_ptr,_ = _buffer('smooth_factor', smooth, device, torch.bfloat16, (pk,), 8)
    fn = _load(library)
    with torch.cuda.device(device):
        codes = torch.empty((pm,pk//2), dtype=torch.uint8, device=device)
        scales = torch.empty((pk//16,pm), dtype=torch.float8_e4m3fn, device=device)
        rank = torch.empty((pm,32), dtype=torch.float32, device=device)
        stream = torch.cuda.current_stream(device)
        # Raw launches do not record caller-owned cross-stream reads with the PyTorch allocator.
        for tensor in (x,down,smooth,codes,scales,rank):
            tensor.record_stream(stream)
        status = fn(x_ptr,codes.data_ptr(),scales.data_ptr(),down_ptr,rank.data_ptr(),smooth_ptr,
                    m,k,pm,pk,int(recode),stream.cuda_stream)
    if status:
        raise RuntimeError(f'bw_stored_scale returned CUDA error {status}')
    return codes,scales,rank


def _binding(core, recode, library):
    def quantize_input(x, pad_size=256):
        if pad_size != 256:
            raise ValueError('The native activation encoder requires pad_size=256')
        return quantize(x,core,recode=recode,library=library)
    return quantize_input


class StoredScaleDeployment:
    """Switch only the activation quantizer on specified original PixArt native sites.

    The rank-down, up, scale and main FP4 weights remain resident. Disjoint instances
    can manage different parts of one transformer. Call set_mode between generations.
    """

    def __init__(self, transformer, sites, *, library=DEFAULT_LIBRARY):
        sites = tuple(sites)
        if len(sites) != len(set(sites)) or not all(isinstance(s,str) and s for s in sites):
            raise ValueError('Expected unique native projection names')
        self.sites = tuple(sorted(sites))
        self.library = Path(library)
        self.cores = {}
        self.bindings = {}
        for name in self.sites:
            layer = transformer.get_submodule(name)
            if not isinstance(layer,NativeQuantLinear) or (layer.outer,layer.spatial,layer.rank) != ('unit',False,32):
                raise ValueError('Unsupported ordinary PixArt projection at ' + name)
            core = layer.native
            _check_core(core)
            if 'quantize' in vars(core):
                raise ValueError('Selected native core already has an instance quantizer at ' + name)
            if any(c is core for c in self.cores.values()):
                raise ValueError('Two requested projection names share a physical native core')
            self.cores[name] = core
            self.bindings[name] = {mode:_binding(core, mode == 'recode', self.library) for mode in MODES[1:]}
        self.mode = 'wheel'

    def set_mode(self, mode):
        if mode not in MODES:
            raise ValueError('Unknown stored scale mode')
        # Detect interference before changing any site, including when reusing a warm pipeline.
        for name, core in self.cores.items():
            expected = MISSING if self.mode == 'wheel' else self.bindings[name][self.mode]
            if vars(core).get('quantize',MISSING) is not expected:
                raise RuntimeError('Another caller changed the quantizer at ' + name)
        if mode == self.mode:
            return
        for name, core in self.cores.items():
            if mode == 'wheel':
                del core.quantize
            else:
                core.quantize = self.bindings[name][mode]
        self.mode = mode

    def restore(self):
        self.set_mode('wheel')
