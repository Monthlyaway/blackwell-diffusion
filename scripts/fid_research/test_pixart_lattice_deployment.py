"""CPU integration fixtures for release, plain and hybrid PixArt rank-down switching."""
from contextlib import ExitStack
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

import pixart_lattice_deployment as deploy
import pixart_lattice_gauge as gauge
import pixart_rank32_atomic_lattice as pilot


class Core:
    def __init__(self, d, u):
        self.precision, self.rank, self.torch_dtype = "nvfp4",32,torch.bfloat16
        self.in_features = self.out_features = 128
        self.proj_down, self.proj_up = d.clone(),u.clone()

    def quantize(self,x,pad_size=256):
        return ("wheel",pad_size,x)


class TestDeployment(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.fused = stack.enter_context(patch.object(deploy.fused,"make_quantize", side_effect=self.fake_fused))
        self.layout = stack.enter_context(patch.object(deploy.fixed,"validate_layout",return_value=(deploy.fixed.analytic_offsets(),dict(analytic_offsets_equal_empirical=True))))
        stack.enter_context(patch.object(deploy.fused,"_load_kernel",return_value=True))
        self.project = stack.enter_context(patch.object(deploy.fixed,"packed_projection",return_value="fixed-hidden"))
        stack.enter_context(patch.object(torch.cuda,"_lazy_init",side_effect=AssertionError("CPU fixture started CUDA")))
        stack.enter_context(patch.object(torch.cuda,"synchronize",side_effect=AssertionError("CPU fixture synchronized")))
        self.generate = stack.enter_context(patch.object(deploy,"generate_one",return_value="image"))
        self.model = deploy.Deployment.__new__(deploy.Deployment)
        self.model.native = SimpleNamespace()
        self.packer = pilot.NunchakuWeightPacker(4)
        self.d = self.packer.pack_lowrank_weight(torch.ones(32,128).bfloat16(),down=True)
        self.u = self.packer.pack_lowrank_weight(torch.ones(128,32).bfloat16(),down=False)
        item = dict(inputs=128,outputs=128,exponents=[2]*32,original=dict(up=pilot.words(self.u),down=pilot.words(self.d)))
        self.gu = gauge.folded_words(self.u,item,False)
        self.gd = gauge.folded_words(self.d,item,True)
        item["folded"] = dict(up=pilot.words(self.gu),down=pilot.words(self.gd))
        names = [f"transformer_blocks.{i}.{s}" for i in range(28) for s in
                 ("attn1.to_q","attn1.to_k","attn1.to_v","attn1.to_out.0","attn2.to_q","attn2.to_k","attn2.to_v","attn2.to_out.0","ff.net.0.proj","ff.net.2")]
        self.g = dict(design_sha256="synthetic",layers={n:item for n in names})
        self.core = {n:Core(self.d,self.u) for n in names}
        self.key = "transformer_blocks.0.attn2.to_k"
        self.fo = "transformer_blocks.0.attn2.to_out.0"
        self.unchanged = "transformer_blocks.0.attn1.to_q"

    @staticmethod
    def fake_fused(c,lattice,library,**matches):
        if lattice:
            assert matches["matched_down"] is c.proj_down and matches["matched_up"] is c.proj_up
        else:
            assert not matches
        return lambda x,pad_size=256: ("lattice" if lattice else "plain",pad_size,x)

    def test_modes_candidate_and_restoration(self):
        candidate = self.u*2
        self.model._prepare(self.core,self.g,{self.key:candidate},"/unused/lib.so")
        candidate.zero_()
        self.model.activate("release")
        self.assertEqual(self.core[self.key].quantize(1)[0],"wheel")
        self.assertTrue(torch.equal(self.core[self.key].proj_up,self.u*2))
        self.model.activate("plain")
        self.assertEqual(self.fused.call_count,252)
        self.assertEqual(self.core[self.key].quantize(1)[0],"plain")
        self.assertEqual(self.core[self.fo].quantize(1)[0],"wheel")
        self.assertTrue(torch.equal(self.core[self.fo].proj_down,self.d))
        self.assertTrue(torch.equal(self.core[self.key].proj_up,self.gu*2))
        self.model.activate("hybrid")
        self.assertEqual(self.fused.call_count,504)
        self.assertEqual(self.core[self.key].quantize(1)[0],"lattice")
        self.assertEqual(self.core[self.fo].quantize(2),("wheel",256,"fixed-hidden"))
        self.assertTrue(torch.equal(self.core[self.unchanged].proj_down,self.gd))
        self.assertTrue(torch.equal(self.core[self.fo].proj_up,self.u))
        self.layout.assert_called_once()
        self.model.activate("hybrid")
        self.assertEqual(self.fused.call_count,504)
        self.assertEqual(self.model.image("hybrid",{"id":"x"}),"image")
        with self.assertRaisesRegex(ValueError,"Activate"):
            self.model.image("plain",{})
        self.model.restore()
        self.model.restore()
        for n,c in self.core.items():
            self.assertTrue(torch.equal(c.proj_up,self.u) and torch.equal(c.proj_down,self.d))
            self.assertNotIn("quantize",vars(c))
        self.assertIsNone(self.model.current)

    def test_first_activation_failure_rolls_back(self):
        patched = Mock(return_value="underlying")
        self.core[self.key].quantize = patched
        self.model._prepare(self.core,self.g,{self.key:self.u*2},"/unused/lib.so")
        def fail(c,**kwargs):
            if c is self.core["transformer_blocks.1.attn1.to_k"]:
                raise RuntimeError("construction failed during activation")
            return self.fake_fused(c,**kwargs)
        self.fused.side_effect = fail
        with self.assertRaisesRegex(RuntimeError,"construction failed"):
            self.model.activate("hybrid")
        self.assertIs(self.core[self.key].quantize,patched)
        for c in self.core.values():
            self.assertTrue(torch.equal(c.proj_down,self.d) and torch.equal(c.proj_up,self.u))
        self.assertIsNone(self.model.current)

    def test_aliases_and_non_kv_candidate_rejected(self):
        self.core[self.key].proj_up = self.core[self.fo].proj_up
        with self.assertRaisesRegex(ValueError,"aliases"):
            self.model._prepare(self.core,self.g,{},'/unused')
        self.core[self.key].proj_up = self.u.clone()
        with self.assertRaisesRegex(ValueError,"text K/V"):
            self.model._prepare(self.core,self.g,{self.fo:self.u},'/unused')
        with self.assertRaisesRegex(ValueError,"aliased"):
            deploy.checked_sites(self.core|{self.fo:self.core[self.key]},self.g)

if __name__ == "__main__":
    unittest.main()
