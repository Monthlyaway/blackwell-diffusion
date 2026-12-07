"""CPU checks for rank/channel layout, packed weight restoration and terminal up VJP."""
import hashlib
from types import SimpleNamespace

import torch
from deepcompressor.backend.nunchaku.utils import NunchakuWeightPacker

from blackwell_quant.research.deterministic_down import analytic_offsets, unpack_hidden
from pixart_terminal_up import canonical_up, gradient_and_moment, metadata, pack_up, physical_ff


def main():
    torch.set_num_threads(2)
    rng = torch.Generator().manual_seed(217)
    lut = analytic_offsets()
    # Measured against a native 256x32 label matrix on this 5090.
    expected_sha = "be5f9956f256a0e5a020df63acf86c7c58fdc62ab8a93350313c37c89a8c0e78"
    assert hashlib.sha256(lut.numpy().tobytes()).hexdigest() == expected_sha
    n = 514
    hidden = torch.randn(768, 32, generator=rng)
    hidden[n:] = 99  # Padded rows are never included in scores or second moments.
    physical = torch.empty_like(hidden)
    physical.view(-1, 8192)[:, lut.long()] = hidden.view(-1, 8192)
    assert torch.equal(unpack_hidden(physical, lut), hidden)
    logical = torch.randn(1152, 32, generator=rng).bfloat16()
    packed = pack_up(logical)
    native = SimpleNamespace(proj_up=packed, bias=torch.zeros(1,1152,dtype=torch.bfloat16), precision="nvfp4",
                             wtscale=.7, act_unsigned=False)
    layer = SimpleNamespace(native=native, outer="unit", spatial=False, rank=32, physical_rank=32,
                            out_features=1152, physical_out=1152, physical_in=4608)
    pipe = SimpleNamespace(transformer=SimpleNamespace(transformer_blocks=[SimpleNamespace(
        ff=SimpleNamespace(net=[None, None, layer]))]))

    def kernel(quantized_x, ascales, lora_act, output):
        up = NunchakuWeightPacker(4).unpack_lowrank_weight(native.proj_up, down=False).float()
        h = unpack_hidden(lora_act, lut)[:len(output)].bfloat16().float()
        output.copy_(h @ up.T)
        return output

    native.forward_quant = kernel
    q = torch.zeros(768, 4608//2, dtype=torch.uint8)
    scales = torch.zeros(4608//16, 768, dtype=torch.float8_e4m3fn)
    base = kernel(q, scales, physical, torch.empty(n, 1152, dtype=torch.bfloat16))
    p = dict(qact=q, ascales=scales, lora_act=physical, output_meta=metadata(base),
             packed_bias=native.bias, precision="nvfp4", wtscale=.7, act_unsigned=False,
             physical_in=4608, physical_out=1152, rank=32, unpadded_rows=n, logical_ff_shape=[2,n//2,1152],
             positional=["quantized_x","ascales"], keywords=["lora_act","output"])
    for k in ("qact","ascales","lora_act"):
        p[k+"_meta"] = metadata(p[k])
    c = {"packed":p,"ff":base.reshape(p["logical_ff_shape"])}
    assert torch.equal(canonical_up(pipe), logical)
    ff, original = physical_ff(pipe, c, logical)
    assert original and torch.equal(ff, c["ff"])
    changed = (logical + 1).bfloat16()
    ff, original = physical_ff(pipe, c, changed)
    assert not original and not torch.equal(ff, c["ff"])
    assert torch.equal(ff.flatten(0,1), (hidden[:n].bfloat16().float() @ changed.float().T).bfloat16())
    assert torch.equal(canonical_up(pipe), logical)
    def fail(*args, **kwargs):
        raise RuntimeError("simulated kernel failure")
    native.forward_quant = fail
    try:
        physical_ff(pipe, c, changed)
    except RuntimeError as error:
        assert str(error) == "simulated kernel failure"
    else:
        raise AssertionError("kernel error should propagate")
    assert torch.equal(canonical_up(pipe), logical)

    cot = torch.randn(n, 1152, generator=rng).bfloat16()
    grad, moment = gradient_and_moment(cot.view(2,n//2,1152), physical)
    w = logical.double().requires_grad_()
    h = hidden[:n].bfloat16().double()
    ref, = torch.autograd.grad((h @ w.T).bfloat16(), w, grad_outputs=cot)
    torch.testing.assert_close(grad.double(), ref, rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(moment.double(), h.T@h/n, rtol=1e-5, atol=1e-5)
    print({"layout_sha256":expected_sha, "actual_rows":n, "padded_rows":len(hidden),
           "max_gradient_abs_error_vs_autograd_fp64":float((grad-ref).abs().max()),
           "max_moment_abs_error_vs_fp64":float((moment-h.T@h/n).abs().max())})


if __name__ == "__main__":
    main()
