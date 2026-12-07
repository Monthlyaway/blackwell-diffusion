"""CPU checks for physical SANA depth coordinates, source binding and scoped fixed-order search."""
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

from deepcompressor.backend.nunchaku.utils import NunchakuWeightPacker
import torch

import sana_depth_weights as depth


class DepthTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proposals=depth.load_proposals()
        cls.ids=depth.parent.read(depth.PARENT/"fid_implementation.json")["physical_sha256"]

    def test_real_parent_all_25_physical_anchors_reproduce(self):
        for k,v in depth.parent.GRID:
            point=(k,k,k,k,v)
            with self.subTest(k=k,v=v):
                self.assertEqual(depth.physical_hash(self.proposals,point),self.ids[depth.parent.label((k,v))])

    def test_unpacked_real_extrapolations_match_each_five_block_band_and_v(self):
        point=(-.5,1.5,.25,.75,.5)
        bank=depth.packed_bank(self.proposals,point)
        packer=NunchakuWeightPacker(4)
        for i in range(20):
            for axis in ("k","v"):
                name=f"transformer_blocks.{i}.attn2.to_{axis}"
                a,b=self.proposals[name]
                gain=point[i//5] if axis=="k" else point[-1]
                expected=((1.-gain)*a.double()+gain*b.double()).bfloat16()
                actual=packer.unpack_lowrank_weight(bank[name],down=False)
                self.assertTrue(torch.equal(actual[:2240],expected))
                self.assertEqual(torch.count_nonzero(actual[2240:]),0)

    def test_signed_zero_and_endpoint_aliases(self):
        name=depth.NAMES[0]
        a,b=(x.clone() for x in self.proposals[name])
        a[0,0]=-0.; b[0,0]=0.
        data={**self.proposals,name:(a,b)}
        for point,sgn in (((0.,)*5,True),((1.,)*5,False)):
            packed=depth.packed_bank(data,point)[name]
            un=NunchakuWeightPacker(4).unpack_lowrank_weight(packed,down=False)
            self.assertEqual(bool(torch.signbit(un[0,0])),sgn)
        self.assertNotEqual(depth.physical_hash(data,(0.,)*5),self.ids["k0_v0"])
        self.assertEqual(depth.physical_hash(data,(-0.,)*5),depth.physical_hash(data,(0.,)*5))

    def test_invalid_coordinates_and_corrupt_original_or_proposal(self):
        for p in ((),(0.,)*4,(0,0,0,0,1.50001),(-.5001,0,0,0,0),(0,0,float("nan"),0,0)):
            with self.assertRaises(ValueError):
                depth.packed_bank(self.proposals,p)
        name=depth.NAMES[0];a,b=self.proposals[name]
        for wrong in ((a.float(),b),(a,b.T),(a,torch.full_like(b,float("nan")))):
            with self.assertRaises(ValueError):
                depth.packed_bank({**self.proposals,name:wrong},(0.,)*5)
        with self.assertRaises(ValueError):
            depth.packed_bank({},(0.,)*5)

    def native(self):
        targets=depth.packed_bank(self.proposals,(0.,)*5)
        return SimpleNamespace(pipe=SimpleNamespace(transformer=object()),
                               bound=SimpleNamespace(targets=targets,current=self.ids["k0_v0"]))

    def test_distinct_labels_share_bank_and_restore_without_altering_native_forward(self):
        native=self.native()
        labels={"anchor":(0.,)*5,"other":(1.,1.,1.,1.,0.),"alias":(1.,1.,1.,1.+1e-14,0.)}
        original={n:t.clone() for n,t in native.bound.targets.items()}
        with patch.object(depth.parent,"NativeSANA",return_value=native), patch.object(depth,"DeterministicDown") as down:
            d=depth.DepthDeployment(self.proposals,labels)
            down.assert_not_called()
        self.assertEqual(len(d.banks),2)
        with self.assertRaises(ValueError):
            d.image("anchor",{})
        with d.enabled():
            self.assertEqual(d.activate("other"),self.ids["k4_v0"])
            stored={n:t._version for n,t in native.bound.targets.items()}
            self.assertEqual(d.activate("alias"),d.physical["other"])
            self.assertEqual({n:t._version for n,t in native.bound.targets.items()},stored)
            d.activate("anchor")
            for n,t in native.bound.targets.items():
                self.assertTrue(torch.equal(t.view(torch.int16),original[n].view(torch.int16)))
            with patch.object(depth.parent,"generate_one",return_value="sample") as gen:
                self.assertEqual(d.image("anchor",{"id":"p"}),"sample")
                gen.assert_called_once_with(native.pipe,"sana",{"id":"p"},1024,20)

    def test_stable_search_is_scoped_and_mismatched_layout_rejected(self):
        native=self.native()
        # Exercise the actual controller context manager; inject no GPU cores for this CPU state-machine check.
        ctrl=depth.DeterministicDown.__new__(depth.DeterministicDown)
        ctrl.validation=depth.parent.read(depth.PARENT.parent/"deterministic_down_pilot16/layout_validation.json")
        ctrl.active=False
        ctrl.modules=[]
        with ExitStack() as stack:
            stack.enter_context(patch.object(depth.parent,"NativeSANA",return_value=native))
            stack.enter_context(patch.object(depth,"DeterministicDown",return_value=ctrl))
            gen=stack.enter_context(patch.object(depth.parent,"generate_one",return_value="sample"))
            d=depth.DepthDeployment(self.proposals,{"anchor":(0.,)*5},stable=True)
            d.activate("anchor")
            with self.assertRaises(RuntimeError):
                d.image("anchor",{})
            with self.assertRaisesRegex(ValueError,"interrupt"):
                with d.enabled():
                    self.assertTrue(ctrl.active)
                    self.assertEqual(d.image("anchor",{}),d.image("anchor",{}))
                    raise ValueError("interrupt")
            self.assertFalse(ctrl.active)
            self.assertEqual(gen.call_count,2)
            ctrl.validation=dict(ctrl.validation,layout_sha256="different")
            with self.assertRaisesRegex(ValueError,"validation"):
                depth.DepthDeployment(self.proposals,{"anchor":(0.,)*5},stable=True)

    def test_wrong_uncentered_bank_rejected_before_installing_model(self):
        name=depth.NAMES[0];a,b=self.proposals[name]
        bad={**self.proposals,name:(a,-b)}
        with patch.object(depth.parent,"NativeSANA") as load:
            with self.assertRaisesRegex(ValueError,"uncentered"):
                depth.DepthDeployment(bad,{"anchor":(0.,)*5})
            load.assert_not_called()


if __name__=="__main__":
    main()
