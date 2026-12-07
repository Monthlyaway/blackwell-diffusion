"""Regression tests for physical aliasing, scoring contrasts and archived trajectory identity."""
from contextlib import ExitStack, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import sana_mjhq_crossfit_confirm as confirm


class CrossfitConfirmation(unittest.TestCase):
    def test_refit_aliases_before_ordinary_fid(self):
        stock, raw = [0.]*32, [-.5,.5]*16
        for gains, alias, count in ((stock,confirm.STOCK,0),(raw,confirm.RAW,0),([.5]*32,confirm.CROSS,400)):
            arms = {"raw_0.5":raw,"candidate":gains}
            roles = {"uniform_0.5":"candidate"}
            scores = {k:(99. if k == "uniform_0.5" else 100.) for k in confirm.fit.FAMILIES}
            full = dict(gains=raw,selected="raw_0.5")
            sel = dict(winner="uniform_0.5", scores={k:dict(fid120=v) for k,v in scores.items()},
                       original_gains=raw,original_winner="raw_0.5",deployed_gains=gains,full_arm="candidate")
            choice = confirm.decisions(full,sel,dict(fids=scores,winner="uniform_0.5"),dict(arms=arms,roles=roles))
            self.assertEqual((choice["aliases"][confirm.CROSS],choice["new_quality_images"]),(alias,count))
            self.assertEqual(len(choice["clock_arms"]),3 if count else 2)
            with self.assertRaisesRegex(ValueError,"two-fold"):
                confirm.decisions(full,dict(sel,original_winner="other"),dict(fids=scores,winner="uniform_0.5"),
                                  dict(arms=arms,roles=roles))

    def test_paired_deletion_compares_each_native_policy_to_both_controls(self):
        x = np.arange(60,dtype=float).reshape(20,3)
        banks = dict(reference=x, native_stock=x+1.,native_selected=x+.5,native_crossfit=x+.25)
        result = confirm.statistics(banks,np.repeat(np.arange(10),2))
        for k,v in (("crossfit_minus_full_fit",-.5625),("crossfit_minus_stock",-2.8125),
                    ("full_fit_minus_stock",-2.25)):
            self.assertAlmostEqual(result["contrasts"][k]["value"],v)
            np.testing.assert_allclose(result["contrasts"][k]["t95"],[v,v],atol=1e-7)
            self.assertEqual(len(result["contrasts"][k]["deleted"]),10)
        banks[confirm.CROSS] = banks[confirm.RAW]
        self.assertEqual(confirm.statistics(banks,np.repeat(np.arange(10),2))["contrasts"]["crossfit_minus_full_fit"]["t95"],[0.,0.])

    def test_generate_one_new_bank_then_replay_without_gpu_or_reference_extraction(self):
        spec=confirm.read(confirm.PARENT/"holdout_protocol.json")
        rows=[dict(id=f"matched{i}",filename=f"matched{i}",seed=10+i,category="cat") for i in range(2)]
        gains=[.5]*32
        plan=dict(new_quality_images=2,gains={confirm.CROSS:gains})
        arm=confirm.CROSS
        class Live:
            expected={arm:confirm.parent.deploy.expected_trace(spec,("native",gains))}
            calls=0
            def activate(self,a):
                self.active=a
            def image(self,a,row):
                assert self.active == a
                self.calls+=1
                self.trace=self.expected[a]
                return Image.new("RGB",(1024,1024),color=(row["seed"],0,0))
            def restore(self):
                pass
        class Evaluator:
            def fid_features(self,files):
                assert len(files) == 2 and all(p.parent.name == arm for p in files)
                return np.zeros((len(files),2048),np.float32)
        live=Live()
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            folder=Path(tmp)/"confirm"
            stack.enter_context(patch.multiple(confirm,FOLDER=folder,QUALITY=folder/"quality.json"))
            prepare=stack.enter_context(patch.object(confirm.cap.midpoint,"prepare_device"))
            stack.enter_context(patch.object(confirm.parent.deploy,"Deployment",return_value=live))
            stack.enter_context(patch.object(confirm,"ImageEvaluator",return_value=Evaluator()))
            stack.enter_context(patch.object(confirm,"score_precision",side_effect=nullcontext))
            confirm.generate(rows,spec,plan,"same-run")
            confirm.generate(rows,spec,plan,"same-run")
            self.assertEqual((live.calls,prepare.call_count),(2,1))
            self.assertEqual([p.name for p in (folder/"features").iterdir()],[arm+".npz"])
            with self.assertRaises(ValueError):
                confirm.generate(rows,spec,plan,"other-run")

    def test_observed_pixel_source_and_portable_order(self):
        spec=confirm.read(confirm.PARENT/"holdout_protocol.json")
        r = dict(id="matched",filename="matched",seed=17,category="species")
        arm,run=confirm.CROSS,"testing"
        with TemporaryDirectory() as temp:
            folder=Path(temp)
            roles={arm:("native",[.5]*32)}
            signature=confirm.parent.deploy.expected_trace(spec,roles[arm])
            class Live:
                expected={arm:signature}
                def activate(self,a):
                    self.active=a
                def image(self,a,row):
                    assert self.active == a
                    self.trace=signature
                    return Image.new("RGB",(1024,1024))
            observer=confirm.parent.observed.ObservedImages(Live(),folder,run)
            confirm.row_images(folder,r,[arm],run,observer)
            a=confirm.check_observations(folder,[r],[arm],roles,spec,run,read_pixels=True)
            png=folder/"images"/arm/"matched.png"
            png.unlink()
            self.assertEqual(a,confirm.check_observations(folder,[r],[arm],roles,spec,run))
            with self.assertRaisesRegex(ValueError,"observed"):
                confirm.check_observations(folder,[r],[arm],{arm:("native",[-.5]*32)},spec,run)
            with self.assertRaisesRegex(ValueError,"ordinary row"):
                confirm.check_observations(folder,[dict(r,seed=18)],[arm],roles,spec,run)


if __name__ == "__main__":
    unittest.main()
