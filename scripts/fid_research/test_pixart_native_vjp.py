"""CPU shape/VJP tests; --audit additionally repacks and reads all 280 real PixArt layers."""
import argparse
from pathlib import Path
from unittest import TestCase, main
from safetensors import safe_open
import torch
from torch import nn

from blackwell_quant.artifacts import expand_state
from blackwell_quant.native import build_native
from blackwell_quant.runtime import image_token_layer
from pixart_native_vjp import (CONFIG, FIT, ROOT, STATE, NativePixArtVJP, _NativeFunction, analytic_offsets,
                               digest, effective, hidden_rows, physical_up, read, sha_tensor, up_vjp)
from pixart_terminal_gradient import record


class MockPackedLinear(nn.Module):
    def __init__(self, hidden, offsets, output_weight):
        super().__init__()
        self.hidden,self.offsets,self.output_weight=hidden,offsets,output_weight
        self.calls=0

    def quantize(self,x):
        self.calls+=1
        packed=torch.zeros((len(x)+255)//256*256,32)
        logical=torch.zeros_like(packed)
        logical[:len(x)].copy_(self.hidden)
        packed.reshape(-1,8192)[:,self.offsets]=logical.reshape(-1,8192)
        return None,None,packed

    def forward(self,x):
        self.quantize(x.reshape(-1,x.shape[-1]))
        return x@self.output_weight.T


class ShapeAndGradient(TestCase):
    def test_frozen_native_value_actual_hidden_and_gain_chain(self):
        gen=torch.Generator().manual_seed(1218)
        for rows in (5,257):
            x=torch.randn(2,rows,4,generator=gen,dtype=torch.bfloat16).transpose(0,1).requires_grad_()
            h=torch.randn(2*rows,32,generator=gen)
            w=torch.randn(6,4,generator=gen,dtype=torch.bfloat16)
            surrogate=torch.randn(6,4,generator=gen,dtype=torch.bfloat16)
            direction=torch.randn(6,32,generator=gen)
            lut=analytic_offsets().long()
            core=MockPackedLinear(h,lut,w)
            gains=torch.tensor([.5,.25],requires_grad=True)
            dy=torch.randn(rows,2,6,generator=gen,dtype=torch.bfloat16)
            y=_NativeFunction.apply(x,gains[1],surrogate,direction,core.forward,core,lut)
            self.assertTrue(torch.equal(y,x.detach()@w.T))
            self.assertEqual(core.calls,1)
            dx,dg=torch.autograd.grad(y,(x,gains),dy)
            self.assertEqual(core.calls,1)
            self.assertTrue(torch.equal(dx,dy@surrogate))
            exact_up=dy.float().reshape(-1,6).T@h.bfloat16().float()
            self.assertEqual(float(dg[0]),0.)
            self.assertAlmostEqual(float(dg[1]),float((exact_up*direction).sum()),places=5)
            # Explicit centered differences along the smooth gain model use the same true BF16 hidden.
            step=.01
            plus=(h.bfloat16().double()@(direction.double()*step).T)
            fd=(2*plus*dy.reshape(-1,6).double()).sum()/(2*step)
            torch.testing.assert_close(dg[1].double(),fd,atol=2e-3,rtol=1e-5)

    def test_frozen_non_kv_never_calls_quantizer_twice(self):
        x=torch.ones(6,4,dtype=torch.bfloat16,requires_grad=True)
        core=MockPackedLinear(torch.ones(6,32),analytic_offsets().long(),torch.ones(3,4,dtype=torch.bfloat16))
        w=torch.arange(12).reshape(3,4).bfloat16()
        y=_NativeFunction.apply(x,None,w,None,core.forward,core,core.offsets)
        dx=torch.autograd.grad(y.sum(),x)[0]
        self.assertEqual(core.calls,1)
        self.assertTrue(torch.equal(dx,torch.ones_like(y)@w))

    def test_smoothing_coordinates_and_shape_guard(self):
        # Exact integer-valued products. The low-rank down already uses unsmoothed input coordinates.
        sm=torch.tensor([2.,4.])
        r=torch.tensor([[4.,12.]])
        d=torch.tensor([[2.,4.]],dtype=torch.bfloat16)
        u=torch.tensor([[3.]],dtype=torch.bfloat16)
        self.assertTrue(torch.equal(effective(r/sm,d,u),torch.tensor([[8.,15.]],dtype=torch.bfloat16)))
        a=torch.tensor([[.34375]],dtype=torch.bfloat16)
        b=torch.tensor([[.34765625]],dtype=torch.bfloat16)
        self.assertTrue(torch.equal(physical_up(a,b,.5),((a.double()+b.double())/2).bfloat16()))
        with self.assertRaises(ValueError):
            hidden_rows(torch.ones(256,32),257,analytic_offsets().long())


def audit():
    """Use normal CPU packing, then run the same readback on the complete model shell. No CUDA calls."""
    torch.set_num_threads(3)
    model=nn.Module()
    meta=read(CONFIG.with_name("layer_metadata.json"))
    fit=read(FIT/"protocol.json")
    teacher=ROOT/"artifacts/models/pixart/transformer/diffusion_pytorch_model.safetensors"
    if fit["teacher_sha256"]!=digest(teacher):
        raise ValueError("Wrong BF16 teacher")
    with safe_open(teacher,framework="pt") as archive:
        keys=set(archive.keys())
        for name in meta:
            state=expand_state(torch.load(STATE/(name+".pt"),weights_only=True,map_location="cpu",mmap=True))
            params={k:state.get(k) for k in ("residual","down","up","smooth","permutation","scales","global_scale")}
            bias=archive.get_tensor(name+".bias").bfloat16() if name+".bias" in keys else None
            module=build_native(**params,bias=bias,image_tokens=image_token_layer(name),outer=state["config"]["activation_outer"])
            parent=model
            for segment in name.split(".")[:-1]:
                if segment not in parent._modules:
                    parent.add_module(segment,nn.Module())
                parent=parent.get_submodule(segment)
            parent.add_module(name.split(".")[-1],module)
    ops=NativePixArtVJP(model)
    g=torch.tensor([.5,.5],requires_grad=True)
    physical={}
    for value in (0.,.5,1.):
        pair=g.detach().new_full((2,),value).requires_grad_()
        with ops.at(pair):
            physical[str(value)]={name:sha_tensor(ops.layers[name].native.proj_up) for name in ops.kv}
        if any(not torch.equal(ops.layers[name].native.proj_up,ops.kv[name][-1]) for name in ops.kv):
            raise ValueError("Context restoration mismatch")
    # Forced body failure must restore both physical weights and normal method binding.
    try:
        with ops.at(g):
            raise ArithmeticError("cleanup test")
    except ArithmeticError:
        pass
    if any("forward" in module.__dict__ for module in ops.layers.values()):
        raise ValueError("Native call binding was not restored")
    actual=read(ROOT/"results/pixart/masked_kv_fid_v1/search/execution.json")["packed_weights"]
    from pixart_last_step_paired2000 import objhash
    if any(objhash(physical[a])!=actual[b] for a,b in (("0.0","svd32"),("0.5","half_keys_values"),("1.0","keys_values"))):
        raise ValueError("CPU packed gain hashes differ from actual searched native weights")
    out=ROOT/"results/pixart/native_trajectory_vjp_v1/projection_cpu_audit.json"
    record(out,dict(**ops.proof,source_kind="CPU packing and readback of 280 actual on-disk states, no GPU execution",
                    test_source_sha256=digest(Path(__file__)),
                    published_gpu_gain_hashes={b:actual[b] for b in ("svd32","half_keys_values","keys_values")},
                    effective_bf16_bytes=sum(v.numel()*v.element_size() for v in ops.baseline.values())),immutable=True)
    print(out,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--audit",action="store_true")
    args,rest=p.parse_known_args()
    if args.audit:
        audit()
    else:
        main(argv=[__file__,*rest])
