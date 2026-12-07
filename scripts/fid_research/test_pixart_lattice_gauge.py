"""CPU checks for rank gauge installation, original-basis gain variants and restoration."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch

import pixart_lattice_gauge as gauge
import pixart_rank32_atomic_lattice as p


class TestGauge(unittest.TestCase):
    def setUp(self):
        rand = torch.Generator().manual_seed(132)
        self.packer = p.NunchakuWeightPacker(4)
        self.d = torch.randn(32,128,generator=rand).bfloat16()
        self.u = torch.randn(128,32,generator=rand).bfloat16()
        d = self.packer.pack_lowrank_weight(self.d,down=True)
        u = self.packer.pack_lowrank_weight(self.u,down=False)
        self.core = SimpleNamespace(proj_down=d.clone(),proj_up=u.clone())
        e = np.arange(32,dtype=np.int32)%5 - 2
        self.item = dict(inputs=128,outputs=128,exponents=e.tolist(),original=dict(down=p.words(d),up=p.words(u)))
        self.fd = gauge.folded_words(d,self.item,True)
        self.fu = gauge.folded_words(u,self.item,False)
        self.item["folded"] = dict(down=p.words(self.fd),up=p.words(self.fu))
        self.g = dict(layers={"l":self.item})

    def test_installs_variant_original_words_and_restores(self):
        with self.assertRaisesRegex(RuntimeError,"simulated"):
            with gauge.installed({"l":self.core},self.g):
                self.assertTrue(torch.equal(self.fd,self.core.proj_down) and torch.equal(self.fu,self.core.proj_up))
                with self.assertRaisesRegex(ValueError,"folded baseline"):
                    gauge.project_up("l",self.core.proj_up,self.g)
                variant = (self.u.float()+0.03125).bfloat16()
                packed = self.packer.pack_lowrank_weight(variant,down=False)
                self.core.proj_up.copy_(gauge.project_up("l",packed,self.g))
                out = self.packer.unpack_lowrank_weight(self.core.proj_up,down=False)
                back = np.ldexp(out.float().numpy(),gauge.exponent_array(self.item))
                np.testing.assert_array_equal(back,variant.float().numpy())
                raise RuntimeError("simulated")
        self.assertEqual(self.item["original"]["up"],p.words(self.core.proj_up))
        self.assertEqual(self.item["original"]["down"],p.words(self.core.proj_down))

    def test_preflights_entire_collection_before_writing(self):
        wrong = SimpleNamespace(proj_down=self.core.proj_down.clone(),proj_up=self.fu.clone())
        with self.assertRaisesRegex(ValueError,"Unexpected original"):
            with gauge.installed({"l":self.core,"other":wrong},dict(layers={"l":self.item,"other":self.item})):
                self.fail("wrong baseline reached live context")
        self.assertEqual(self.item["original"]["down"],p.words(self.core.proj_down))

    def test_missing_layer_and_unsafe_exponents(self):
        with self.assertRaisesRegex(ValueError,"Incomplete"):
            with gauge.installed({},self.g):
                self.fail("empty input passed")
        with self.assertRaisesRegex(ValueError,"32 integer"):
            gauge.folded_words(self.core.proj_up,self.item|{"exponents":[128]*32},False)

if __name__ == "__main__":
    unittest.main()
