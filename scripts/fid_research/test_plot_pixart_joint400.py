"""CPU fixtures for the eight-policy joint PixArt FID / deployment latency chart."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt

import plot_deployment_summary as main_plot
import plot_fid_latency as plot
import plot_pixart_joint400 as joint
from test_plot_pixart_masked_kv import save


class JointChartTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=plot.ROOT)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root/"pixart"/joint.STUDY
        self.folder.mkdir(parents=True)
        self.done = self.folder/"completion.json"
        self.clock = self.folder/"latency.json"
        self.points, self.intervals, self.pending = [], [], []

    def collect(self, report=None):
        with patch.object(plot,"RESULTS",self.root), patch.object(joint,"verified",return_value=report) as verify:
            result = joint.collect(plot,self.points,self.intervals,self.pending)
        self.assertEqual(verify.call_count,int(report is not None))
        return result

    def test_partial_is_pending_and_never_opens_the_producer(self):
        save(self.clock,{"uncommitted":True})
        self.assertIsNone(self.collect())
        self.assertEqual((self.points,self.intervals),([],[]))
        self.assertEqual(self.pending[0]["missing"],[plot.rel(self.done)])

    def fixture(self, alias=False):
        roles = {k:k for k in joint.NAMES}
        if alias:
            roles["poll"] = "physical_fd"
        arms = list(dict.fromkeys(roles.values()))
        manifest = self.folder/"rows.json"
        rows = [dict(id=f"fixture-{i}",seed=583+i,category=str(i%10)) for i in range(400)]
        mh = save(manifest,rows)
        ref = self.folder/"reference.npz"
        ref.write_bytes(b"real features")
        timed = arms+["bf16"]
        med = {k:1.+i/8 for i,k in enumerate(timed)}
        samp = {k:[dict(id=r["id"],seed=r["seed"],seconds=v) for r in rows[3:13]] for k,v in med.items()}
        sh = save(self.clock,dict(run="session",samples=samp,median_seconds=med))
        registered = save(self.folder/"protocol.json",{"roles":list(roles)})
        def times(k):
            return dict(median_seconds=med[k],min_seconds=med[k],max_seconds=med[k],bf16_speedup=med["bf16"]/med[k])
        info = {}
        fid = {k:90.-i*.45 for i,k in enumerate(arms)}
        for k in arms:
            bank = self.folder/(k+".npz")
            bank.write_bytes(k.encode())
            paired = {}
            for ctrl in ("svd32","grid_center"):
                d = fid[k]-fid[ctrl]
                paired[ctrl] = dict(delta=d,delete_group_deltas=[d]*10,se=0.,approximate_t95=[d,d])
            info[k] = dict(aliases=[a for a,b in roles.items() if b==k],physical="physical-"+k,gains=[0.,0.],
                           family="nvfp4",rank=32,scores=dict(fid=fid[k]),source=dict(path=plot.rel(bank),sha256=plot.digest(bank)),
                           paired=paired,**times(k))
        result = dict(status="measured",model="pixart",n=400,new_quality_images=0,role_to_arm=roles,arms=info,
                  timing_only={"bf16":dict(family="bf16",**times("bf16"))},timing=dict(path=plot.rel(self.clock),sha256=sh),
                  protocol=registered,manifest=dict(path=plot.rel(manifest),sha256=mh),reference=dict(path=plot.rel(ref),sha256=plot.digest(ref)),
                  settings=dict(steps=20,resolution=1024),new_warmup_calls=3*len(timed),new_timed_calls=10*len(timed),
                  group_sha256="groups",quality_sources=["trajectory","reference","fd","poll"])
        save(self.done,result)
        return result

    def test_points_preserve_all_roles_source_deltas_and_bf16_clock(self):
        report = self.fixture(alias=True)
        audit = self.collect(report)
        self.assertEqual(len(self.points),7)
        self.assertEqual({r["method"] for r in self.points},set(report["arms"]))
        self.assertEqual(audit["timing_only"]["seconds"],report["timing_only"]["bf16"]["median_seconds"])
        self.assertNotIn("fid",audit["timing_only"])
        self.assertEqual({r["timing_sha256"] for r in self.points},{report["timing"]["sha256"]})
        self.assertEqual(len(self.intervals),12)
        self.assertTrue(any("FID secant = Observed endpoint" in s for s in joint.notes(audit)))
        for s in self.intervals:
            src = report["arms"][s["candidate"]]["paired"][s["baseline"]]
            self.assertEqual(s["difference"],src["delta"])
            self.assertEqual(s["approximate_t95"],src["approximate_t95"])
        x = self.points[0]
        low = dict(x,protocol="pixart_coordinate400")
        high = dict(x,protocol="unified_native5000",count=5000)
        self.assertEqual(main_plot.panel_rows([low,*self.points],"pixart"),self.points)
        self.assertEqual(main_plot.panel_rows([*self.points,high],"pixart"),[high])

    def test_changed_features_and_rehashed_wrong_timing_seed_rejected(self):
        report = self.fixture()
        bad = self.folder/"svd32.npz"
        old = bad.read_bytes()
        bad.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError,"image-feature"):
            self.collect(report)
        bad.write_bytes(old)
        clock = plot.read(self.clock)
        clock["samples"]["bf16"][0]["seed"] = -1
        report["timing"]["sha256"] = save(self.clock,clock)
        save(self.done,report)
        with self.assertRaisesRegex(ValueError,"timing samples"):
            self.collect(report)

    def test_eight_entry_legend_has_space_for_bf16_and_main_axis_contains_only_quality(self):
        report = self.fixture()
        audit = self.collect(report)
        out = self.root
        with patch.object(plt,"close"):
            main_plot.draw(self.points,out,plot.STYLE,[audit["timing_only"]])
            fig=plt.gcf()
            fig.canvas.draw()
            self.assertEqual(len(fig.axes[0].collections),8)
            texts = fig.axes[1].texts
            renderer = fig.canvas.get_renderer()
            boxes = sorted([t.get_window_extent(renderer) for t in texts],key=lambda b:b.y0)
            for prev,current in zip(boxes,boxes[1:]):
                self.assertLess(prev.y1,current.y0)
            self.assertTrue(any("BF16 timing only" in t.get_text() for t in texts))
            self.assertTrue(any(t.get_text()=="FID gradient (last step)" for t in texts))
        plt.close(fig)
        plot.render(self.points,self.intervals,out,timing_only=[audit["timing_only"]])
        self.assertTrue((out/"fid_latency.pdf").is_file() and (out/"fid_latency_main.png").is_file())


if __name__=="__main__":
    unittest.main()
