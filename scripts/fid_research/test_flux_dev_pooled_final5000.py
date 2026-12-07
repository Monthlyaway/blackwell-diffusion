"""Exercise the preregistered pooled dev gate and native writer → CPU reader with fixture images."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
import torch

import flux_dev_pooled_final5000 as final
from test_flux_dev_final5000 import FixtureCampaign
import search_flux_gains

old,pooled=final.old,final.pooled
save=final.save


class FinalPooledDevTests(unittest.TestCase):
    def setUp(self):
        self.ctx=ExitStack()
        self.addCleanup(self.ctx.close)
        self.root=Path(self.ctx.enter_context(TemporaryDirectory(dir=old.ROOT)))
        self.ctx.enter_context(patch.object(final,"OUT",self.root/"final"))
        self.pool=pooled.OUT
        self.ctx.enter_context(patch.object(pooled,"OUT",self.root/"pool"))

    def test_register_locks_sources_and_rejects_late_second_bank(self):
        for s in ("challenger.json","protocol.json","implementation.json","new_fit128.json"):
            save(pooled.OUT/s,final.read(self.pool/s))
        (pooled.OUT/".run.lock").touch()
        study,rows,search=final.register()
        self.assertEqual((len(rows),len(search),study["steps"]),(5000,128,50))
        protocol=final.OUT/"protocol.json"
        before=(protocol.stat().st_mtime_ns,final.digest(protocol))
        final.register()
        self.assertEqual(before,(protocol.stat().st_mtime_ns,final.digest(protocol)))
        protocol.unlink()
        (pooled.OUT/"extra128").mkdir()
        with self.assertRaisesRegex(ValueError,"Preregister before"):
            final.register()
        self.assertFalse(protocol.exists())

    def write_ordinary(self,chosen,candidate=1.9,ratio=1.05):
        self.ctx.enter_context(patch.object(pooled,"SOURCE",self.root/"original"))
        for p in ("protocol.json","implementation.json","challenger.json","extra128/execution.json","confirm/execution.json"):
            save(pooled.OUT/p,{})
        for p in ("design.json","selection.json","confirmation.json","latency.json"):
            save(pooled.SOURCE/p,{})
        save(final.OUT/"protocol.json",{})
        path=pooled.OUT/"selection.json"
        save(path,dict(gains=chosen,n=256,real_n=2500))
        clock=pooled.SOURCE/"latency.json"
        score=dict(status="measured",n=256,selection=final.digest(path),clock=str(clock.relative_to(old.ROOT)),
                   clock_sha256=final.digest(clock),points={pooled.POOLED:chosen,pooled.UNIT:list(old.BASE),pooled.MATCHED:list(old.BASE)},
                   scores={pooled.POOLED:candidate,pooled.UNIT:2.},median_seconds={pooled.POOLED:ratio,pooled.UNIT:1.})
        save(pooled.OUT/"completion.json",score)
        self.ctx.enter_context(patch.object(pooled,"bind",return_value="fixture"))
        self.ctx.enter_context(patch.object(pooled,"confirm"))

    def test_missing_completion_cannot_generate_or_freeze(self):
        with patch.object(pooled,"confirm",side_effect=AssertionError("started fitting")):
            with self.assertRaises(FileNotFoundError):
                final.select()
        self.assertFalse((final.OUT/"selection.json").exists())

    def test_gate_inherited_zero_images(self):
        self.write_ordinary(list(old.BASE),2.,1.)
        self.closed("inherited")

    def test_gate_fid_tie_zero_images(self):
        self.write_ordinary([1.,1.0625],2.,1.)
        self.closed("not_advanced")

    def test_gate_latent_slowdown_zero_images(self):
        self.write_ordinary([1.,1.0625],1.9,1.051)
        self.closed("not_advanced")

    def closed(self,status):
        with patch.object(old,"measured",side_effect=AssertionError("ran gated GPU evaluation")):
            d=final.select()
            final.evaluate(None,[],[])
        record=final.read(final.OUT/"completion.json")
        self.assertEqual((d["status"],d["advance"],record["status"],record["n"],record["new_images"]),(status,False,status,0,0))
        self.assertFalse((final.OUT/"design.json").exists())
        save(final.OUT/"design.json",{})
        with self.assertRaisesRegex(ValueError,"Closed pooled gate"):
            final.select()

    def test_checksum_change_invalidates_gate(self):
        self.write_ordinary([1.,1.0625])
        self.assertTrue(final.select()["advance"])
        save(pooled.OUT/"challenger.json",dict(altered=True))
        with self.assertRaisesRegex(ValueError,"promotion differs"):
            final.read_decision()

    def test_native_writer_paired_score_bf16_and_read_only_resume(self):
        self.write_ordinary([1.,1.0625])
        decision=final.select()
        self.assertTrue(decision["advance"])
        rows=[]
        for i in range(20):
            p=self.root/f"{i}.png"
            Image.new("RGB",(8,8),(i,0,0)).save(p)
            rows.append(dict(id=str(i),seed=i,filename=str(i),prompt=str(i),reference_image=str(p)))
        manifest=self.root/"panel.json"
        save(manifest,rows)
        study=dict(feature_policy=dict(extractor_sha256=final.digest(old.DEFAULT_ASSETS/"inception-2015-12-05.pt"),
                   blas_thread_environment={}),package_versions={},base_component_hashes={},
                   generator_tf32=dict(matmul=torch.backends.cuda.matmul.allow_tf32,cudnn=torch.backends.cudnn.allow_tf32),
                   source={"official":{"encoder_provenance":{"fixture":True}}})
        archive=final.read(old.ROOT/"artifacts/data/image_assets.json")["files"][0]["sha256"]
        self.ctx.enter_context(patch.multiple(old,MANIFEST=manifest,Campaign=FixtureCampaign,exclusive=lambda:None,
                                               source_metadata=lambda *a:study["source"],complete_references=lambda r:archive))
        self.ctx.enter_context(patch.object(search_flux_gains,"exclusive",lambda:None))
        self.ctx.enter_context(patch.multiple(old.flux_dev,encode_rows=lambda r:None,embedding_path=lambda r:Path(r["reference_image"]),
                                       load_pipeline=lambda kind:object(),generate_one=lambda pipe,r,**kw:Image.new("RGB",(8,8))))
        self.ctx.enter_context(patch.multiple(torch.cuda,synchronize=lambda:None,empty_cache=lambda:None,
                                  get_device_name=lambda:"5090 fixture",get_device_capability=lambda:(12,0)))
        final.evaluate(study,rows,rows)
        end=final.read(final.OUT/"completion.json")
        self.assertEqual((end["n"],end["new_images"],end["status"]),(20,40,"measured"))
        self.assertEqual(end["confirmation_sha256"],final.digest(final.OUT/"confirmation.json"))
        with patch.object(old,"measured",side_effect=AssertionError("regenerated images on resume")):
            final.evaluate(study,rows,rows)
        scores,clock=final.verify_measurement(study,rows,rows,decision)
        self.assertEqual(set(clock["measurements"]),{"selected","official","bf16"})
        self.assertLess(scores["paired_selected_minus_official"]["full"]["difference"],0.)
        scores["paired_selected_minus_official"]["leave_group_out_delta"][0]+=.5
        save(final.OUT/"confirmation.json",scores)
        with self.assertRaisesRegex(ValueError,"disagree"):
            final.verify_measurement(study,rows,rows,decision)


if __name__=="__main__":
    unittest.main()
