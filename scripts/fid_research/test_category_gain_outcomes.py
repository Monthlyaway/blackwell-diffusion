"""CPU-only outcome admission, arm identity and independently recomputed paired FID."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch

import numpy as np

import category_gain_outcomes as result
from test_plot_pixart_masked_kv import save


class GainOutcomes(unittest.TestCase):
    def setUp(self):
        self.ctx=ExitStack()
        self.addCleanup(self.ctx.close)
        self.base=Path(self.ctx.enter_context(TemporaryDirectory()))
        self.results=self.base/"results"
        self.ctx.enter_context(patch.multiple(result,ROOT=self.base,RESULTS=self.results))
        # Metric implementation fingerprints are from the installed sources.
        self.ctx.enter_context(patch.object(result.chart,"rel",side_effect=lambda p:str(Path(p).relative_to(self.base))))
        self.cover={"unit":[1.,1.],"fit":[.9375,1.]}
        self.ctx.enter_context(patch.object(result,"registered_arms",return_value=(self.cover,[])))
        self.queries=dict(ordinary=self.cover["unit"],balanced=self.cover["fit"])

    def test_registered_and_absent_2000_roles_remain_distinct_until_measured(self):
        absent=[1.,1.0625]
        with patch.object(result,"_panel",side_effect=AssertionError("opened a pending archive")):
            out=result.inspect("sana",2000,dict(ordinary=self.cover["unit"],balanced=absent),self.cover)
            self.assertEqual(out["status"],"pending")
            self.assertEqual([v["status"] for v in out['policies'].values()],["pending","absent"])
            self.assertNotIn("paired",out)
            self.assertEqual(result.inspect("sana",2000,dict.fromkeys(self.queries,absent),self.cover)["status"],"absent")
            with self.assertRaisesRegex(ValueError,"coverage"):
                result.inspect("sana",2000,self.queries,{"fit":absent})

    def prepare(self,n):
        panel=self.base/"artifacts/data/search_confirm256.json" if n==256 else self.results/"fid_protocol/verification2000.json"
        blob=self.base/"pixel.bin"
        blob.write_bytes(b"fixture")
        rows=[dict(id=f"id{i}",seed=i,filename=str(i),reference_image=str(blob)) for i in range(n)]
        psha=save(panel,rows)
        root=self.results/"flux"/result.FOLDERS["flux",n]
        save(root/"confirmation.json",{})
        fin=self.base/"feat"
        fin.mkdir()
        x=np.random.default_rng(11).normal(size=(n,3))
        banks={fin/"real.npz":("ref",x)}
        report=[]
        shifts=[.25,.08]
        for (role,gain),shift in zip(self.cover.items(),shifts,strict=True):
            path=fin/(role+".npz")
            matrix=x+shift
            banks[path]=(role,matrix)
            # The population covariance is unchanged by translation.
            value=3*shift**2
            params=dict(gains=gain,features_sha256=role,roles=[role])
            report.append((dict(parameters_json=json.dumps(params),quality_manifest_sha256=psha,fid=value,seconds=.85,
                timing_source='time',timing_sha256='timeh',score_source='score',score_sha256='scoreh'),path))
        self.ctx.enter_context(patch.object(result,"_panel",return_value=(report,fin/"real.npz","ref")))
        self.ctx.enter_context(patch.object(result,"_images",side_effect=lambda p,*args:banks[p]))
        # In this low-dimensional test, derive the score using the independent covariance routine instead of a 2000² SVD.
        from paired_fid_sensitivity import paired_difference
        self.ctx.enter_context(patch.object(result.chart.FeatureMetrics,"fid",
                 side_effect=lambda g,r:paired_difference(g[1],r[1],r[1])["candidate"]))
        return report

    def test_fid256_identity_is_exact_and_missing_second_arm_has_no_effect_estimate(self):
        self.prepare(256)
        same=dict.fromkeys(self.queries,self.cover["fit"])
        done=result.inspect("flux",256,same,self.cover)
        self.assertEqual(done["paired"]["approximate_t95"],[0.,0.])
        self.assertEqual(done["policies"]["balanced"]["feature_sha256"],"fit")
        partial=result.inspect("flux",256,dict(self.queries,balanced=[1.13,1.07]),self.cover)
        self.assertEqual(partial["status"],"partial")
        self.assertNotIn("paired",partial)
        self.assertNotIn("fid",partial["policies"]["balanced"])

    def test_verified_2000_two_distinct_arms_and_changed_score(self):
        report=self.prepare(2000)
        data=result.inspect("flux",2000,self.queries,self.cover)
        self.assertEqual(data["status"],"measured")
        diff=data["paired"]
        self.assertEqual((diff["seed"],diff["groups"],diff["identical_configuration"]),(20261207,10,False))
        self.assertAlmostEqual(diff["difference"],3*(.08**2-.25**2))
        self.assertAlmostEqual(diff["difference"],np.mean(diff["approximate_t95"]))
        report[1][0]["fid"]+=.5
        with self.assertRaisesRegex(ValueError,"FID or cohort"):
            result.inspect("flux",2000,self.queries,self.cover)

    def test_flux2000_reads_original_and_new_interleaved_timing_receipts(self):
        hold=result.hold
        root=self.results/"flux"/result.FOLDERS["flux",2000]
        original=self.results/"flux/parent"
        shared=self.results/"flux/shared"
        self.ctx.enter_context(patch.multiple(hold,SHARED=shared,SEARCH=original))
        rows=[dict(id=f"v{i}") for i in range(2000)]
        search=[dict(filename=f"s{i}",seed=i) for i in range(128)]
        sec_file=self.base/"artifacts/data/search.json"
        setup=dict(source={"custom":"svd"},steps=4,resolution=1024,feature_policy={})
        dh=save(shared/"design.json",setup)
        save(original/"design.json",setup)
        save(original/"device.json",dict(gpu="RTX 5090"))
        save(shared/"protocol.json",dict(verification_manifest_sha256="ver",verification_rows_sha256=result.row_hash(rows),
             search_manifest_sha256=save(sec_file,search)))
        save(root/"design.json",dict(setup,extension={}))
        save(root/"selection.json",{})
        def timing(gain,value):
            return dict(median_seconds=value,repeats=10,warmup=3,gains=gain,
                        samples=[dict(filename=r["filename"],seed=r["seed"],seconds=value) for r in search[3:13]])
        unit=self.cover["unit"]
        fit=self.cover["fit"]
        first,second,third=timing(unit,.9),timing(fit,.8),timing(unit,1.)
        common={"shared_block":dict(baseline=first,chosen=third)}
        save(shared/"latency.json",dict(design_sha256=dh,measurements=common))
        extra=dict(baseline=third,chosen=second)
        tp=root/"timing/fit.json"
        save(tp,extra)
        save(root/"confirmation.json",dict(timing=dict(common,fit=extra)))
        arms={}
        for key,gain,src,t in (("unit",unit,shared,first),("fit",fit,root,second)):
            path=src/"custom/verification2000"/result.chart.gain_tag(gain,9)/"features.npz"
            save(path.parent/"fid.json",{})
            arms[key]=result.chart.Arm(path,key,3.,t,dict(gains=gain),[key],key,key,"gain")
        ref=shared/"verification2000/real.npz"
        self.ctx.enter_context(patch.object(result.chart,"flux_extended",return_value=(arms,(ref,"refid"),[],"ver")))
        self.ctx.enter_context(patch.object(result,"read_feature",return_value=(object(),{})))
        verify=self.ctx.enter_context(patch.object(hold,"verified",return_value=object()))
        class FixtureMetrics:
            def fid(self,*args):
                return 3.
        measurements,_,_=result._flux2000(root,rows,FixtureMetrics())
        self.assertEqual([call.args[-1] for call in verify.call_args_list],[shared,root])
        self.assertEqual([m["timing_source"] for m,_ in measurements],
                         [result.chart.rel(shared/"latency.json"),result.chart.rel(tp)])
        save(tp,dict(baseline=third,chosen=first))
        with self.assertRaisesRegex(ValueError,"timing differs"):
            result._flux2000(root,rows,FixtureMetrics())

    def test_image_content_and_order_bind_reference(self):
        p=self.base/"photo.jpg"
        p.write_bytes(b"a")
        rows=[dict(id=str(i),reference_image=str(p)) for i in range(2)]
        bank=self.base/"real.npz"
        np.savez(bank,features=np.zeros((2,2048)),ids=["0","1"],
                 provenance=json.dumps(dict(image_hashes=[result.digest(p)]*2)))
        result._images(bank,rows,True)
        with self.assertRaisesRegex(ValueError,"row order"):
            result._images(bank,rows[::-1],True)
        p.write_bytes(b"b")
        with self.assertRaisesRegex(ValueError,"Image bytes"):
            result._images(bank,rows,True)


if __name__=="__main__":
    unittest.main()
