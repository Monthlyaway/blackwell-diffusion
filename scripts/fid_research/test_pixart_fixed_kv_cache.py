from contextlib import nullcontext
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from pixart_fixed_kv_cache import CacheContractError,StaticKVRequest,same_bits
from pixart_fixed_kv_cache_pilot import MODES,schedule,traces


class Fake(nn.Module):
    def __init__(self):
        super().__init__()
        self.k=nn.Linear(4,4,bias=False)
        self.v=nn.Linear(4,4,bias=False)
        self.delta=0
        self.fail=False

    def forward(self,encoder_hidden_states,encoder_attention_mask):
        del encoder_attention_mask
        x=encoder_hidden_states+self.delta
        out=self.k(x)+self.v(x)
        if self.fail:
            raise RuntimeError("request failed")
        return out


class RequestTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(39)
        self.m=Fake().eval().requires_grad_(False)
        self.ctrl=SimpleNamespace(active=True)
        self.ctx=StaticKVRequest(self.m,{"k":self.m.k,"v":self.m.v},self.ctrl,steps=3)
        self.x=torch.randn(2,3,4)
        self.mask=torch.ones((2,3),dtype=torch.int64)
        self.kw=dict(encoder_hidden_states=self.x,encoder_attention_mask=self.mask)

    def test_cached_and_audit_compute_counts(self):
        with torch.inference_mode():
            expected=self.m(**self.kw)
            for mode in ("audit","cached"):
                with self.ctx.on(mode) as report:
                    for _ in range(3):
                        torch.testing.assert_close(self.m(**self.kw),expected,rtol=0,atol=0)
                self.assertEqual(report["physical_evaluations"],6 if mode=="audit" else 2)
                self.assertEqual(report["hits"],0 if mode=="audit" else 4)
                self.assertEqual(report["first_inputs_compared"],4 if mode=="audit" else 0)
                self.assertEqual(report["raw_guard_bytes"],self.x.numel()*4+self.mask.numel()*8)
                self.assertEqual(report["retained_output_bytes"],0 if mode=="audit" else self.x.numel()*8)
                self.assertFalse(self.ctx.active)

    def test_reset_after_reuse_weights_and_exception(self):
        original=self.m.k.forward
        with torch.inference_mode():
            with self.assertRaisesRegex(RuntimeError,"request failed"):
                with self.ctx.on("cached"):
                    self.m(**self.kw)
                    self.m.fail=True
                    self.m(**self.kw)
            self.m.fail=False
            self.assertEqual(self.m.k.forward,original)
            self.assertFalse(self.ctx.active)
            self.m.k.weight.fill_(8.)
            self.kw["encoder_hidden_states"]=self.x*2
            expected=self.m(**self.kw)
            with self.ctx.on("cached") as report:
                for _ in range(3):
                    torch.testing.assert_close(self.m(**self.kw),expected,rtol=0,atol=0)
            self.assertEqual(report["physical_evaluations"],2)

    def test_projected_changes_visible_under_audit(self):
        with torch.inference_mode(),self.ctx.on("audit") as data:
            for i in range(3):
                self.m.delta=i
                self.m(**self.kw)
        self.assertEqual(data["unequal_projected_inputs"],{"k":2,"v":2})
        self.assertFalse(same_bits(torch.tensor([0.]),torch.tensor([-0.])))

    def test_reject_in_place_raw_or_weight_change(self):
        for key in ("input","weight","new_input"):
            with torch.inference_mode(),self.assertRaisesRegex(CacheContractError,"changed"):
                with self.ctx.on("cached"):
                    self.m(**self.kw)
                    if key=="input":
                        self.x.add_(1)
                    if key=="new_input":
                        self.kw["encoder_hidden_states"]=self.x.clone()
                    if key=="weight":
                        self.m.k.weight.mul_(.5)
                    self.m(**self.kw)
            self.assertFalse(self.ctx.active)

    def test_reject_nesting_or_incomplete_request(self):
        with self.assertRaisesRegex(CacheContractError,"frozen inference"):
            with self.ctx.on("cached"):
                pass
        with torch.inference_mode(),self.assertRaisesRegex(CacheContractError,"Incomplete"):
            with self.ctx.on("cached"):
                with self.assertRaisesRegex(CacheContractError,"non-overlapping"):
                    with self.ctx.on("cached"):
                        pass
                self.m(**self.kw)
        self.ctrl.active=False
        with torch.inference_mode(),self.assertRaisesRegex(CacheContractError,"fixed native"):
            with self.ctx.on("cached"):
                pass


class PlanTests(unittest.TestCase):
    def test_common_prompt_order_and_coverage(self):
        rows=[dict(id=f"{g}/{i}",category=g) for g in map(str,range(10)) for i in range(4)]
        selected,warm=traces(rows)
        self.assertEqual(len({r["category"] for r in selected}),10)
        self.assertEqual(len({r["id"] for r in selected+warm}),13)
        self.assertEqual(traces(rows[::-1]),(selected,warm))
        order=schedule(warm+selected)
        self.assertEqual(len(order),13)
        self.assertTrue(all(set(p)==set(MODES) for p in order))
        self.assertEqual(order,schedule(warm+selected))


if __name__=="__main__":
    unittest.main()
