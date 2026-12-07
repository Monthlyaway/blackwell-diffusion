"""CPU checks of two-phase physical execution, FID selection, replay and exports."""
from collections import Counter
from contextlib import ExitStack, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
import pixart_time_contrast_fid as study


class Core:
    def __init__(self):
        self.native=SimpleNamespace(transformer=torch.nn.Identity())
        self.weights={a:{key:torch.tensor([v],dtype=torch.float32) for key,v in zip(("to_k","to_v"),vals)}
            for a,vals in {"svd32":(0,0),"static":(5,5),"early":(9,5),"late":(4,5)}.items()}
        self.target={k:v.clone() for k,v in self.weights["svd32"].items()}
        self.current="svd32"
        self.trace=[]
        self.call_count=20
        self.raise_at=None
        self.static_hooks=[]
    def activate(self,tag):
        if self.current!=tag:
            for k,v in self.weights[tag].items():
                self.target[k].copy_(v)
            self.current=tag
    def render(self,*args):
        self.trace=[]
        for i in range(self.call_count):
            self.native.transformer(torch.tensor(1.))
            self.trace.append(tuple(x.item() for x in self.target.values()))
            if i==self.raise_at:
                raise RuntimeError("interrupted transformer")
        return self.trace.copy()
    def image(self,tag,row):
        assert self.current==tag
        self.static_hooks.append(len(self.native.transformer._forward_pre_hooks))
        return self.render()


class TimeContrast(unittest.TestCase):
    def setUp(self):
        self.core=Core()
        self.roles=dict(candidate=("early","late",True),static=("static","static",False),svd32=("svd32","svd32",False),
                        equivalence=("static","static",True))
        self.engine=study.ScheduledDeployment(self.core,self.roles)

    def test_native_call_order_cached_maps_and_static_controls(self):
        with patch.object(study.grid,"generate_one",side_effect=self.core.render),patch.object(self.engine,"install_k",wraps=self.engine.install_k) as install:
            for role in ("candidate","candidate","svd32","candidate","static","equivalence"):
                self.engine.activate(role)
                calls=self.engine.image(role,{})
                if role=="candidate":
                    self.assertEqual(calls,[(9.,5.)]*4+[(4.,5.)]*16)
                elif role=="svd32":
                    self.assertEqual(calls,[(0.,0.)]*20)
                else:
                    self.assertEqual(calls,[(5.,5.)]*20)
            self.assertEqual([x.args[0] for x in install.call_args_list],["early","late"]*3+["static","static"])
            self.assertEqual(self.core.static_hooks,[0,0])
            self.assertEqual(len(self.core.native.transformer._forward_pre_hooks),0)

    def test_cleanup_after_wrong_step_count_or_sampler_exception(self):
        with patch.object(study.grid,"generate_one",side_effect=self.core.render):
            for n,error_step,exception in ((19,None,ValueError),(21,None,ValueError),(20,6,RuntimeError)):
                self.core.call_count,self.core.raise_at=n,error_step
                self.engine.activate("candidate")
                with self.assertRaises(exception):
                    self.engine.image("candidate",{})
                self.assertFalse(self.core.native.transformer._forward_pre_hooks)
                self.assertEqual(tuple(x.item() for x in self.core.target.values()),(5.,5.))
                with self.assertRaisesRegex(ValueError,"activate"):
                    self.engine.image("candidate",{})
            self.core.call_count,self.core.raise_at=20,None
            self.engine.activate("svd32")
            self.assertEqual(self.engine.image("svd32",{}),[(0,0)]*20)

    def test_frozen_direction_tie_order_and_zero_average_contrast(self):
        for u in study.VALUES.values():
            p=study.phase_points(u)
            self.assertEqual(4*p["first4"][0]+16*p["last16"][0],20*study.K0)
            self.assertEqual(p["first4"][1],p["last16"][1])
        for values,w in (((3,3,3),study.STATIC),((3,2,2),study.POS),((3,2,1),study.NEG)):
            self.assertEqual(study.neighbor_winner(dict(zip((study.STATIC,study.POS,study.NEG),values))),w)
        with self.assertRaises(ValueError):
            study.neighbor_winner(dict(static=1.,plus=float("nan"),minus=4.))
        self.core.weights["late"]["to_v"].zero_()
        with self.assertRaisesRegex(ValueError,"V matrix"):
            study.ScheduledDeployment(self.core,self.roles)

    def test_registration_requires_a_frozen_balanced_unique_confirmation_cohort(self):
        with TemporaryDirectory(dir=study.ROOT) as base, patch.object(study,"OUT",Path(base)):
            path=Path(base)/"fresh400.json"
            lock=Path(base)/"confirm_protocol.json"
            rows=[dict(id=f"row-{i}",prompt=f"unique prompt {i}",category=str(i%10)) for i in range(400)]
            study.record(path,rows)
            with self.assertRaises(FileNotFoundError):
                study.confirmation_manifest()
            study.record(lock,{"manifest_sha256":study.digest(path)})
            self.assertEqual(study.confirmation_manifest()[0],study.proof(path))
            rows[-1]["prompt"]=rows[0]["prompt"].upper()
            study.record(path,rows)
            study.record(lock,{"manifest_sha256":study.digest(path)})
            with self.assertRaisesRegex(ValueError,"manifest"):
                study.confirmation_manifest()

    def fixture(self,stack,static_red,positive_red,negative_red,far_red):
        root=Path(stack.enter_context(TemporaryDirectory(dir=study.ROOT)))
        out=root/"time"
        stack.enter_context(patch.object(study,"OUT",out))
        rows=[dict(id=f"p{i}",filename=f"p{i}",seed=i,category="fixture") for i in range(4)]
        maps={k:{p:(k if k==study.STATIC else k+"_"+p) for p in study.PERIODS} for k in study.VALUES}
        maps[study.BASE]=dict.fromkeys(study.PERIODS,study.BASE)
        bank={}; hashes={}
        for i,tag in enumerate(dict.fromkeys(x for v in maps.values() for x in v.values())):
            bank[tag]={"test_key":torch.tensor([i],dtype=torch.bfloat16)}
            hashes[tag]=study.objhash({a:study.parent.sha_tensor(v) for a,v in bank[tag].items()})
        source=root/"source.png"
        Image.new("RGB",(1024,1024),(static_red,0,0)).save(source)
        real=np.zeros((len(rows),2048),dtype=np.float32)
        static=np.zeros_like(real);static[:,0]=static_red
        scorer={"policy":"fixture"}; spec={"scorer":scorer}
        study.record(out/"implementation.json",{"fixture":True})
        bind=dict(static_png=study.proof(source),confirmation_manifest={},search={},reference={},embeddings="test",
                  row_keys=rows,static_features={},static_score=study.fid_terms(static,real),search_selection={},scorer=scorer)
        stack.enter_context(patch.object(study,"register",return_value=(spec,rows,real,bind,bank,maps,hashes)))
        calls=[]
        class Generator:
            fail_after=None
            def activate(self,arm): pass
            def image(self,arm,row):
                if len(calls)==self.fail_after:
                    raise RuntimeError("interrupted in render")
                calls.append((arm,row["id"]))
                red=dict(equivalence=static_red,plus=positive_red,minus=negative_red,
                         plus_double=far_red,minus_double=far_red)[arm]
                return Image.new("RGB",(1024,1024),(red,0,0))
        class Evaluator:
            def fid_features(self,paths):
                mat=np.zeros((len(paths),2048),dtype=np.float32)
                for j,p in enumerate(paths):
                    with Image.open(p) as im: mat[j,0]=im.getpixel((0,0))[0]
                return mat
        gen=Generator()
        stack.enter_context(patch.object(study.FitRuntime,"generator",return_value=(gen,nullcontext())))
        stack.enter_context(patch.object(study.FitRuntime,"inception",return_value=Evaluator()))
        return out,calls,gen

    def test_only_one_improving_direction_continues_and_completed_rows_resume(self):
        with ExitStack() as stack:
            out,calls,gen=self.fixture(stack,12,21,8,4)
            gen.fail_after=5
            with self.assertRaisesRegex(RuntimeError,"interrupted"):
                study.fit()
            self.assertFalse((out/"fit/selection.json").exists())
            gen.fail_after=None
            result=study.fit()
            self.assertTrue(result["advance"])
            self.assertEqual((result["neighbor_winner"],result["u"],result["new_images"]),("minus",-.25,13))
            self.assertEqual(Counter(a for a,_ in calls),{"equivalence":1,"plus":4,"minus":4,"minus_double":4})
            self.assertEqual(len(set(calls)),len(calls))
            with patch.object(study.FitRuntime,"generator",side_effect=AssertionError("duplicate native image")):
                self.assertEqual(study.verify_fit(),result)
                artifacts=result["packed_exports"]
                self.assertNotEqual(artifacts["first4"]["physical"],artifacts["last16"]["physical"])
                (study.ROOT/artifacts["first4"]["path"]).unlink()
                with self.assertRaises(FileNotFoundError):
                    study.verify_fit()

    def test_static_kept_without_continuation_and_tied_double_retains_positive_neighbor(self):
        for vals,winner,images in (((5,5,6,1),"static",9),((9,4,4,4),"plus",13)):
            with self.subTest(winner=winner), ExitStack() as stack:
                out,calls,gen=self.fixture(stack,*vals)
                result=study.fit()
                self.assertEqual(result["winner"],winner)
                self.assertEqual(result["new_images"],images)
                self.assertEqual(result["advance"],winner!="static")
                self.assertEqual(len(calls),images)
                self.assertEqual((out/"fit/continuation").exists(),winner!="static")
                if winner=="static":
                    self.assertEqual(result["packed_exports"]["first4"],result["packed_exports"]["last16"])

    def test_equivalence_failure_stops_before_neighbors(self):
        with ExitStack() as stack:
            out,calls,gen=self.fixture(stack,5,4,4,4)
            with patch.object(gen,"image",return_value=Image.new("RGB",(1024,1024),(6,0,0))):
                with self.assertRaisesRegex(ValueError,"Zero contrast"):
                    study.fit()
            self.assertFalse((out/"fit/neighbors").exists())


if __name__=="__main__":
    unittest.main()
