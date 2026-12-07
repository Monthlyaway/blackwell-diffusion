"""Exercise pending, skipped, measured and corrupt FLUX.1-dev final figure inputs on CPU."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import plot_fid_latency as plot
from plot_flux_dev_final import collect, notes
from flux_dev_final5000 import BASE, GROUP_SEED, label, row_hash
from test_plot_sana_radius import bank, save, ZeroRealMetrics


class PlotDevFinal(unittest.TestCase):
    def test_all_routes(self):
        with TemporaryDirectory() as temp:
            base = Path(temp)
            with patch.multiple(plot, ROOT=base, RESULTS=base/"results"):
                self.exercise(base)

    def exercise(self, base):
        root = plot.RESULTS/"flux_dev/direct_fid_final5000"
        search = root.parent/"direct_fid_gains_v1"
        marker = root/"completion.json"
        clock = base/"artifacts/data/search.json"
        cohort = plot.RESULTS/"fid_protocol/final5000.json"
        timed = [dict(id=f"t{i}", filename=f"t{i}", seed=i) for i in range(128)]
        panel = [dict(id=f"f{i}",filename=f"f{i}",seed=i) for i in range(5000)]
        ids = [r["id"] for r in panel]
        save(clock, timed)
        save(cohort, panel)
        policy = dict(mode="clean")
        original = dict(model="dev", controls=["official"], train_base="official", steps=50,
                        source={"official":{"encoder_provenance":{"fixture":True}}}, feature_policy=policy,
                        search={"sha256":plot.digest(clock)})
        save(search/"design.json", original)
        spec = dict(rows=5000, model="FLUX.1-dev", search_design_sha256=plot.digest(search/"design.json"),
                    final_manifest_sha256=plot.digest(cohort), final_ids_sha256=row_hash(ids),feature_policy=policy)
        save(root/"protocol.json",dict(design=spec))
        protocol = plot.digest(root/"protocol.json")
        rows, intervals, pending, rejected = [],[],[],[]
        def ingest():
            return collect(plot, ZeroRealMetrics(), rows, intervals, pending, rejected)
        self.assertIsNone(ingest())
        self.assertEqual(len(pending),1)
        chosen=[1.0625,1.]
        def measurement(gain,seconds):
            return dict(gains=gain, median_seconds=seconds, samples=[dict(filename=r["filename"],seed=r["seed"],
                        seconds=seconds) for r in timed[3:13]], repeats=10,warmup=3)
        def gate(candidate,advance):
            save(search/"selection.json", dict(design_sha256=plot.digest(search/"design.json"),chosen=chosen))
            for i in range(2):
                save(search/"rounds"/f"{i}.json",dict(selected=chosen))
            save(search/"confirmation.json",dict(count=256,selection_sha256=plot.digest(search/"selection.json"),
                 controls={"official":dict(gains=list(BASE),fid=8.)},chosen=dict(gains=chosen,fid=candidate)))
            raw=dict(baseline=measurement(list(BASE),1), chosen=measurement(chosen,1.04))
            save(search/"latency.json",dict(measurements={"official":raw}))
            files=("selection.json","confirmation.json","latency.json","rounds/0.json","rounds/1.json")
            save(root/"selection.json",dict(protocol_sha256=protocol,advance=advance,chosen=chosen,
                search_receipts={f:plot.digest(search/f) for f in files},confirmation_fid=dict(official=8.,selected=candidate),
                latency_ratio=1.04,median_seconds=dict(official=1.,selected=1.04)))
            return plot.digest(root/"selection.json")
        sel=gate(8.1,False)
        save(marker,dict(status="not_advanced",n=0,protocol_sha256=protocol,selection_sha256=sel))
        self.assertIsNone(ingest())
        self.assertEqual(len(rejected),1)
        self.assertIn("zero final5000 images",notes(None,rejected)[0])
        sel=gate(7.9,True)
        save(root/"design.json",dict(protocol_sha256=protocol,selection_sha256=sel,source=original["source"],steps=50,
             text_length=512,resolution=1024,guidance=3.5, feature_policy=policy,final_manifest_sha256=plot.digest(cohort)))
        dh=plot.digest(root/"design.json")
        hashes=["fake"]*5000
        real=bank(root/"final5000/real.npz",ids,0,dict(policy,source="real MJHQ",image_hashes=hashes))
        scores={}
        measurements={}
        for name,gain,column,seconds in (("official",list(BASE),2,1),("selected",chosen,1,1.04)):
            folder=root/"official/final5000"/label(gain)
            config=dict(model="flux_dev",execution_kind="native",execution_system="nunchaku_fused_flux_v2",
                denoising_steps=50,encoder_provenance=original["source"]["official"]["encoder_provenance"],
                generation_batch_size=1,resolution=1024,guidance=3.5,max_sequence_length=512,gains=gain,
                control="official",design_sha256=dh,sample_count=5000)
            save(folder/"config.json",config)
            save(folder/"manifest.json",panel)
            sha=bank(folder/"features.npz",ids,column,dict(policy,config_sha256=plot.digest(folder/"config.json"),
                     image_hashes=hashes))
            scores[name]=dict(count=5000,gains=gain,control="official",features_sha256=sha,ref_features_sha256=real,
                              fid=float(column**2))
            save(folder/"fid.json",scores[name])
            measurements[name]=measurement(gain,seconds)
        save(root/"timings/native.json",dict(design_sha256=dh, raw=dict(baseline=measurements["official"],
             chosen=measurements["selected"])))
        bf=measurement([],2.5)
        bf.pop("gains")
        bf["design_sha256"]=dh
        save(root/"timings/bf16.json",bf)
        measurements["bf16"]=bf
        save(root/"latency.json",dict(design_sha256=dh,measurements=measurements,
             speedup_over_bf16={"official":2.5,"selected":2.5/1.04}))
        stats=dict(groups=10,group_size=500,count=5000,seed=GROUP_SEED,full=dict(candidate=1.,control=4.,difference=-3.),
                   leave_group_out_delta=[-3.]*10,delete_group_se=0.,approximate_t95=[-3.,-3.])
        report=dict(n=5000,design_sha256=dh,selection_sha256=sel,gains=chosen,scores=scores,reference_sha256=real,
                    paired_selected_minus_official=stats)
        save(root/"confirmation.json",report)
        end=dict(n=5000,status="measured",protocol_sha256=protocol,selection_sha256=sel,
            confirmation_sha256=plot.digest(root/"confirmation.json"),latency_sha256=plot.digest(root/"latency.json"))
        save(marker,end)
        only=ingest()
        self.assertEqual(len(rows),2)
        self.assertEqual({x["method"] for x in rows},{"official","gain"})
        self.assertEqual(len(intervals),1)
        self.assertEqual(intervals[0]["difference"],-3.)
        self.assertEqual(only["seconds"],2.5)
        self.assertIn("2.5000 s",notes(only,[])[0])
        plot.render(rows,intervals,base)
        self.assertTrue((base/"fid_latency.pdf").is_file())
        stats["approximate_t95"]=[-2.,-1.]
        save(root/"confirmation.json",report)
        end["confirmation_sha256"]=plot.digest(root/"confirmation.json")
        save(marker,end)
        with self.assertRaisesRegex(ValueError,"paired interval"):
            ingest()


if __name__=="__main__":
    unittest.main()
