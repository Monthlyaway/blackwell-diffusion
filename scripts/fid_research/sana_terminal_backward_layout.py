"""Compare the old and contiguous BF16 matrix layouts throughout a SANA decoder input VJP."""
import json
import time

import torch

from sana_terminal_channel_fid import FloatConvolutionBackward, decode, decoder_model
from sana_terminal_blend_register import ROOT, require, sha


class OriginalMatrixLayout(FloatConvolutionBackward):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten.mm.default:
            return func(*args, **(kwargs or {}))
        return super().__torch_dispatch__(func, types, args, kwargs)


def compare():
    rng = torch.Generator().manual_seed(601)
    z = torch.randn(1, 32, 4, 4, generator=rng, requires_grad=True)
    model = decoder_model()
    rgb = decode(model, z)
    cotangent = torch.randn(rgb.shape, generator=rng).bfloat16()
    gradients, seconds = {}, {}
    for name, layout in [('original', OriginalMatrixLayout()), ('contiguous', FloatConvolutionBackward())]:
        start = time.monotonic()
        with layout:
            gradients[name], = torch.autograd.grad(rgb, z, cotangent, retain_graph=name=='original')
        seconds[name] = time.monotonic()-start
    a, b = gradients['original'], gradients['contiguous']
    require(torch.equal(a,b) and a.norm() > 0, 'Decoder VJPs differ in this numerical check')
    return dict(seed=601, latent_shape=list(z.shape), rgb_shape=list(rgb.shape), cpu_threads=torch.get_num_threads(),
                bitwise_equal=torch.equal(a,b), relative_l2=float((a-b).norm()/a.norm()),
                max_abs=float((a-b).abs().max()), seconds=seconds, torch=torch.__version__,
                implementation_sha256=sha(ROOT/'scripts/fid_research/sana_terminal_channel_fid.py'),
                check_sha256=sha(ROOT/'scripts/fid_research/sana_terminal_backward_layout.py'))


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(json.dumps(compare(),indent=2))
