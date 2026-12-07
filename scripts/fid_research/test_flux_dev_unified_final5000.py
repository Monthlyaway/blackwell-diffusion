"""CPU regressions for reusing a measured dev final or filling its official NVFP4 baseline."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
import torch

import flux_dev_unified_final5000 as study
import search_flux_gains
from test_flux_dev_final5000 import FixtureCampaign


class UnifiedDevFinalTests(unittest.TestCase):
    def setUp(self):
        self.ctx = ExitStack()
        self.addCleanup(self.ctx.close)
        self.root = Path(self.ctx.enter_context(TemporaryDirectory(dir=search_flux_gains.ROOT)))
        self.out = self.root/"unified"
        self.ctx.enter_context(patch.object(study,"OUT",self.out))

    def fixture_rows(self):
        rows = []
        for i in range(20):
            path = self.root/(str(i)+".png")
            Image.new("RGB",(8,8),(i,0,0)).save(path)
            rows.append(dict(id=f"fixture:{i}",filename=str(i),seed=i,prompt=str(i),reference_image=str(path)))
        return rows

    def gates(self):
        old_root, pool_root = self.root/"direct", self.root/"pooled"
        self.ctx.enter_context(patch.object(study.old,"OUT",old_root))
        self.ctx.enter_context(patch.object(study.pooled,"OUT",pool_root))
        return old_root, pool_root

    def gate_result(self, root, *, status, n=0):
        save = search_flux_gains.save
        save(root/"protocol.json",dict(fixture="dev final"))
        protocol = study.old.digest(root/"protocol.json")
        advance = status == "measured"
        decision = dict(advance=advance,chosen=[1.0625,1.] if advance else [1.,1.],protocol_sha256=protocol)
        if root == study.pooled.OUT:
            decision["status"] = "advance" if advance else status
        save(root/"selection.json",decision)
        complete = dict(status=status,n=n,selection_sha256=study.old.digest(root/"selection.json"),
                        protocol_sha256=protocol)
        if root == study.pooled.OUT:
            complete["new_images"] = 2*n
        if advance:
            for key in ("confirmation", "latency"):
                fname=root/(key+".json")
                save(fname,dict(fixture=key))
                complete[key+"_sha256"] = study.old.digest(fname)
        save(root/"completion.json",complete)
        return decision

    def test_closed_alias_has_zero_observations_and_only_a_measured_prior_is_inherited(self):
        direct,pool=self.gates()
        for root,status in ((direct,"not_advanced"),(pool,"inherited")):
            decision=self.gate_result(root,status=status)
            self.assertEqual(study.upstream_state(root,decision),"closed")
        self.assertIsNone(study.route({direct:"closed",pool:"closed"}))
        for root,other in ((direct,pool),(pool,direct)):
            with self.subTest(prior=root.name):
                decision=self.gate_result(root,status="measured",n=5000)
                self.assertEqual(study.upstream_state(root,decision),"measured")
                self.assertEqual(study.route({root:"measured",other:"closed"}),root)

    def test_missing_or_changed_source_cannot_be_inherited(self):
        _,pool=self.gates()
        decision=self.gate_result(pool,status="measured",n=5000)
        (pool/"latency.json").write_text('{"replaced":true}')
        with self.assertRaises(ValueError):
            study.upstream_state(pool,decision)
        for file in ("confirmation.json","latency.json"):
            (pool/file).unlink()
        decision=self.gate_result(pool,status="inherited",n=0)
        self.assertEqual(study.upstream_state(pool,decision),"closed")
        path=pool/"completion.json"
        complete=study.old.read(path)
        search_flux_gains.save(path,dict(complete,n=5000))
        with self.assertRaises(ValueError):
            study.upstream_state(pool,decision)

    def native_fixture(self):
        rows=self.fixture_rows()
        save=search_flux_gains.save
        old=study.old
        manifest=self.root/"common.json"
        save(manifest,rows)
        implementation=self.out/"implementation.json"
        save(implementation,{"fixture":True})
        self.ctx.enter_context(patch.object(study,"register",return_value=study.digest(implementation)))
        group_map=study.read(old.SEARCH/"official/group_map.json")
        class CountedCampaign(FixtureCampaign):
            score_calls=0
            timing_calls=0
            image_calls=0
            def __init__(self,args,design,info,control):
                super().__init__(args,design,info,control)
                save(args.output/control/"group_map.json",group_map,immutable=True)
            def image(self,row):
                CountedCampaign.image_calls+=1
                return super().image(row)
            def score(self,*args):
                CountedCampaign.score_calls+=1
                return super().score(*args)
            def benchmark(self,*args):
                CountedCampaign.timing_calls+=1
                return super().benchmark(*args)
        archive=study.read(old.ROOT/"artifacts/data/image_assets.json")["files"][0]["sha256"]
        self.ctx.enter_context(patch.multiple(old,MANIFEST=manifest,Campaign=CountedCampaign,
                              exclusive=lambda:None,complete_references=lambda _:archive))
        self.ctx.enter_context(patch.multiple(old.flux_dev,encode_rows=lambda _:None,
                              embedding_path=lambda r:Path(r["reference_image"]),load_pipeline=lambda kind:object(),
                              generate_one=lambda pipe,r,**kw:Image.new("RGB",(8,8))))
        self.ctx.enter_context(patch.multiple(torch.cuda,synchronize=lambda:None,empty_cache=lambda:None,
                              get_device_name=lambda:"5090 fixture",get_device_capability=lambda:(12,0)))
        self.ctx.enter_context(patch.object(search_flux_gains,"exclusive",lambda:None))
        self.ctx.enter_context(patch.object(study,"check_runtime",
                                           return_value=study.read(old.SEARCH/"device.json")))
        original = study.read(old.SEARCH/"design.json")
        config = {k:original[k] for k in ("source","feature_policy")}
        config.update(package_versions={},base_component_hashes={},
                      generator_tf32=dict(matmul=torch.backends.cuda.matmul.allow_tf32,
                                          cudnn=torch.backends.cudnn.allow_tf32))
        config["feature_policy"]=dict(config["feature_policy"],blas_thread_environment={})
        return config,rows,CountedCampaign

    def test_official_fallback_uses_one_bank_one_timing_and_replays_on_cpu(self):
        cfg,rows,campaign=self.native_fixture()
        self.ctx.enter_context(patch.object(study,"gates",return_value=(cfg,rows,rows,None,None,{"gates":"closed"})))
        with self.assertRaises(FileNotFoundError):
            study.verify()
        result=study.run()
        self.assertEqual((result["status"],result["n"],result["new_images"]),("measured",20,20))
        self.assertEqual((campaign.score_calls,campaign.timing_calls,campaign.image_calls),(1,1,20+13))
        self.assertEqual(set(result["roles"]),{"official"})
        role=result["roles"]["official"]
        self.assertEqual((role["timing_arm"],role["warmup"],role["repeats"]),("baseline",3,10))
        self.assertEqual([(r["filename"],r["seed"]) for r in role["samples"]],
                         [(r["filename"],r["seed"]) for r in rows[3:13]])
        self.assertEqual(study.digest(study.old.ROOT/role["feature_path"]),role["feature_sha256"])
        with patch.object(study,"generate",side_effect=AssertionError("unexpected regeneration")):
            self.assertEqual(study.verify(),result)
            self.assertEqual(study.run(),result)
            clock=self.out/"timings/native.json"
            contents=clock.read_bytes()
            changed=study.read(clock)
            changed["raw"]["baseline"]["samples"][0]["seed"]=-1
            search_flux_gains.save(clock,changed)
            with self.assertRaisesRegex(ValueError,"single-image latency"):
                study.verify()
            clock.write_bytes(contents)
            directory=self.out/"official/final5000"/study.old.label(study.old.BASE)
            (directory/"images"/"1.png").write_bytes(b"changed source")
            with self.assertRaisesRegex(ValueError,"image bytes"):
                study.verify()

    def test_interrupted_single_arm_timing_resumes_from_the_completed_quality_bank(self):
        cfg,rows,campaign=self.native_fixture()
        self.ctx.enter_context(patch.object(study,"gates",return_value=(cfg,rows,rows,None,None,{"gates":"closed"})))
        with patch.object(campaign,"benchmark",side_effect=RuntimeError("interrupted before timing")):
            with self.assertRaisesRegex(RuntimeError,"interrupted before timing"):
                study.run()
        self.assertFalse((self.out/"completion.json").exists())
        self.assertEqual((campaign.score_calls,campaign.image_calls),(1,20))
        directory=self.out/"official/final5000"/study.old.label(study.old.BASE)
        files = ["samples.jsonl","fid.json","features.npz","manifest.json"] + [
            "images/"+r["filename"]+".png" for r in rows]
        archives={p:study.digest(directory/p) for p in files}
        result=study.run()
        self.assertEqual(result["status"],"measured")
        self.assertEqual((campaign.score_calls,campaign.image_calls),(2,20+13))
        self.assertEqual(archives,{p:study.digest(directory/p) for p in archives})

    def test_fully_measured_prior_exposes_native_roles_without_fallback_generation(self):
        cfg,rows,campaign=self.native_fixture()
        old=study.old
        pooled_root=self.root/"already_measured"
        decision=dict(advance=True,chosen=[1.,1.0625],protocol_sha256="fixture")
        search_flux_gains.save(pooled_root/"selection.json",decision)
        with patch.object(old,"OUT",pooled_root):
            old.measured(cfg,rows,rows,decision)
        self.ctx.enter_context(patch.object(study,"gates",return_value=(cfg,rows,rows,pooled_root,decision,{})))
        count=campaign.image_calls
        with patch.object(study,"generate",side_effect=AssertionError("duplicate generation")):
            result=study.run()
            self.assertEqual((result["status"],result["new_images"]),("inherited",0))
            self.assertEqual(set(result["roles"]),{"official","selected"})
            self.assertEqual(result["roles"]["selected"]["gains"],decision["chosen"])
            self.assertEqual(result["roles"]["official"]["timing_arm"],"baseline")
            self.assertEqual(result["roles"]["selected"]["timing_arm"],"chosen")
            self.assertEqual(study.verify(),result)
            self.assertEqual(campaign.image_calls,count)
            self.assertFalse((self.out/"official").exists())
            (self.out/"timings").mkdir()
            with self.assertRaisesRegex(ValueError,"partial fallback"):
                study.run()


if __name__ == "__main__":
    unittest.main()
