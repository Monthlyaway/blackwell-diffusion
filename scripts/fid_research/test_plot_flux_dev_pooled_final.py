"""Exercise pooled dev final admission, uncertainty readback and BF16 timing-only display."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import flux_dev_pooled_final5000 as driver
import plot_deployment_summary as mainplot
import plot_fid_latency as plot
import plot_flux_dev_pooled_final as chart
from test_plot_pixart_masked_kv import save


class PooledDevFinalReportTests(unittest.TestCase):
    def setUp(self):
        self.ctx=ExitStack()
        self.addCleanup(self.ctx.close)
        self.base=Path(self.ctx.enter_context(TemporaryDirectory()))
        self.ctx.enter_context(patch.multiple(plot,ROOT=self.base,RESULTS=self.base/"results"))
        self.root=plot.RESULTS/"flux_dev"/chart.STUDY
        self.ctx.enter_context(patch.object(driver,"OUT",self.root))
        self.rows=[dict(id=f"final-{i}",filename=f"f{i}",seed=i) for i in range(5000)]
        self.search=[dict(id=f"search-{i}",filename=f"s{i}",seed=i) for i in range(128)]
        self.manifest=plot.RESULTS/"fid_protocol/final5000.json"
        self.manifest_sha=save(self.manifest,self.rows)
        self.protocol=save(self.root/"protocol.json",dict(plan=dict(n=5000,final_manifest_sha256=self.manifest_sha)))
        self.study=dict(steps=50,source={"official":"checkpoint"},feature_policy={"mode":"clean"})
        self.ctx.enter_context(patch.multiple(driver.old,ROOT=self.base,MANIFEST=self.manifest))
        self.reg=self.ctx.enter_context(patch.object(driver,"register",return_value=(self.study,self.rows,self.search)))
        self.decision=self.ctx.enter_context(patch.object(driver,"read_decision",side_effect=lambda:plot.read(self.root/"selection.json")))
        self.cache=type("Metrics",(),{"values":{}})()
        self.points,self.intervals,self.pending,self.rejected=[],[],[],[]

    def collect(self):
        self.pending.clear()
        return chart.collect(plot,self.cache,self.points,self.intervals,self.pending,self.rejected)

    def choice(self,status):
        chosen=[1.,1.] if status=="inherited" else [1.,1.0625]
        fids=dict(official=5.,selected={"inherited":5.,"not_advanced":5.1,"advanced":4.9}[status])
        d=dict(status=status,advance=status=="advanced",chosen=chosen,confirmation_fid=fids,
               median_seconds=dict(selected=1.,official=1.),latency_ratio=1.,protocol_sha256=self.protocol,sources={})
        return d,save(self.root/"selection.json",d)

    def test_pending_does_not_create_selection_or_verify_an_unfinished_final(self):
        self.assertIsNone(self.collect())
        self.assertEqual(self.pending[0]["missing"],[plot.rel(self.root/"selection.json")])
        self.assertFalse((self.root/"selection.json").exists())
        self.choice("advanced")
        self.assertIsNone(self.collect())
        self.assertEqual(self.pending[0]["missing"],[plot.rel(self.root/"completion.json")])
        self.reg.assert_not_called()
        self.decision.assert_not_called()
        self.assertFalse(self.points or self.intervals or self.rejected)

    def test_closed_gates_authenticate_but_have_no_quality_or_timing_points(self):
        with patch.object(driver,"verify_measurement",side_effect=AssertionError("closed gate read final outputs")):
            for status in ("inherited","not_advanced"):
                _,sel=self.choice(status)
                end=dict(status=status,n=0,new_images=0,selection_sha256=sel,protocol_sha256=self.protocol)
                save(self.root/"completion.json",end)
                audit=self.collect()
                self.assertEqual((audit["n"],audit["new_images"],audit["status"]),(0,0,status))
                self.assertIn("zero final images"," ".join(chart.notes(audit)))
                self.assertFalse(self.points or self.intervals or self.pending)
                self.assertEqual(self.rejected[-1]["status"],status)
            save(self.root/"completion.json",dict(end,new_images=5000))
            with self.assertRaisesRegex(ValueError,"Closed"):
                self.collect()
            save(self.root/"completion.json",dict(end,selection_sha256="changed"))
            with self.assertRaisesRegex(ValueError,"frozen"):
                self.collect()

    def test_two_measured_native_arms_paired_interval_and_latency_only_bf16(self):
        d,sel=self.choice("advanced")
        old=driver.old
        save(self.base/"artifacts/data/image_assets.json",dict(files=[dict(sha256="ref_images")]))
        embed=self.base/"embedding.dat"
        embed.write_bytes(b"embedding")
        self.ctx.enter_context(patch.object(old.flux_dev,"embedding_path",return_value=embed))
        design=dict(self.study,selection_sha256=sel,protocol_sha256=self.protocol,device="RTX 5090",text_length=512,
                    guidance=3.5,resolution=1024,final_manifest_sha256=self.manifest_sha,reference_archive_sha256="ref_images",
                    ordered_embedding_sha256=old.row_hash([plot.digest(embed)]*(5000+13)))
        dh=save(self.root/"design.json",design)
        real=np.random.default_rng(78).normal(size=(5000,3))
        banks={"official":real+.4,"selected":real+.2}
        self.ctx.enter_context(patch.object(old,"reference",return_value=(real,"real")))
        self.ctx.enter_context(patch.object(old,"verified_features",side_effect=lambda root,study,split,gain,*args:
                               banks["official" if tuple(gain)==old.BASE else "selected"]))
        clocks,scores={},{}
        for role,gain,seconds in (("official",list(old.BASE),1.),("selected",d["chosen"],1.01),("bf16",[],2.5)):
            samples=[dict(filename=r["filename"],seed=r["seed"],seconds=seconds) for r in self.search[3:13]]
            clocks[role]=dict(warmup=3,repeats=10,samples=samples,median_seconds=seconds)
            if role!="bf16":
                clocks[role]["gains"]=gain
                scores[role]=dict(fid=float(np.square(banks[role][0]-real[0]).sum()),features_sha256="hash_"+role)
        clocks["bf16"]["design_sha256"]=dh
        save(self.root/"timings/bf16.json",clocks["bf16"])
        raw=save(self.root/"timings/native.json",dict(design_sha256=dh,raw=dict(baseline=clocks["official"],chosen=clocks["selected"])))
        latency=save(self.root/"latency.json",dict(measurements=clocks,design_sha256=dh,speedup_over_bf16={"official":2.5,"selected":2.5/1.01}))
        pair=old.paired_sensitivity(banks["selected"],banks["official"],real,10,old.GROUP_SEED)
        pair.pop("omitted_indices")
        receipt=dict(n=5000,gains=d["chosen"],design_sha256=dh,selection_sha256=sel,reference_sha256="real",
                     scores=scores,paired_selected_minus_official=pair)
        score=save(self.root/"confirmation.json",receipt)
        end=dict(status="measured",n=5000,new_images=10000,protocol_sha256=self.protocol,selection_sha256=sel,
                 confirmation_sha256=score,latency_sha256=latency)
        save(self.root/"completion.json",end)
        audit=self.collect()
        self.assertEqual({r["method"] for r in self.points},{"selected","official"})
        self.assertEqual({(r["count"],r["calls"],r["timing_sha256"]) for r in self.points},{(5000,10,raw)})
        self.assertEqual(self.intervals[0]["approximate_t95"],pair["approximate_t95"])
        bf=audit["timing_only"]
        self.assertEqual((bf["seconds"],bf["calls"]),(2.5,10))
        self.assertNotIn("fid",bf)
        other=dict(self.points[0],protocol="fresh_final5000")
        self.assertEqual(mainplot.panel_rows([other,*self.points],"flux_dev"),self.points)
        with patch.object(plot.plt.Axes,"text",autospec=True,side_effect=plot.plt.Axes.text) as rendered:
            mainplot.draw(self.points,self.base,plot.STYLE,timing_only=[bf])
            self.assertTrue(any("BF16 timing only" in str(c.args[3]) for c in rendered.call_args_list))
        corrupt=dict(pair,approximate_t95=[-3.,-1.])
        new=save(self.root/"confirmation.json",dict(receipt,paired_selected_minus_official=corrupt))
        save(self.root/"completion.json",dict(end,confirmation_sha256=new))
        with self.assertRaisesRegex(ValueError,"disagree"):
            self.collect()


if __name__=="__main__":
    unittest.main()
