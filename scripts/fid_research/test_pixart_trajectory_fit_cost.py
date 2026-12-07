"""CPU accounting tests, including retries, open log boundaries and shared-cotangent paths."""
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pixart_trajectory_fit_cost as cost


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data))


class TestFitCost(unittest.TestCase):
    def test_queue_boundaries_exclude_plot_and_charge_failed_retries(self):
        with TemporaryDirectory() as tmp:
            log=Path(tmp)/"queue"
            second=Path(tmp)/"restart"
            log.write_text("""START target 2026-12-07T01:04:09,333333377+08:00
INCOMPLETE target 2026-12-07T01:04:11,333333399+08:00
START target 2026-12-07T02:04:10,151555559+08:00
COMPLETE target 2026-12-07T02:04:17,151555559+08:00
START other 2026-12-07T02:05:17,151555559+08:00
""")
            second.write_text(log.read_text().splitlines()[3]+"\n")
            stage=cost.boundaries([log,second],["target","missing"])
            self.assertEqual(stage["target"]["total_queue_seconds"],9.)
            self.assertEqual([a["seconds"] for a in stage["target"]["attempts"]],[2.,7.])
            self.assertEqual(len(stage["target"]["attempts"][1]["end"]["logs"]),2)
            self.assertIsNone(stage["missing"]["total_queue_seconds"])
            # Appends unrelated to the measured stage leave its evidence stable.
            with log.open("a") as file:
                file.write("COMPLETE other 2026-12-07T02:50:00+08:00\n")
            self.assertEqual(stage,cost.boundaries([log,second],["target","missing"]))

    def test_unclosed_or_orphaned_log_means_unknown_total(self):
        with TemporaryDirectory() as tmp:
            log=Path(tmp)/"queue"
            log.write_text("""INCOMPLETE target 2026-12-07T01:00:00+08:00
START target 2026-12-07T01:00:01+08:00
START target 2026-12-07T01:55:00+08:00
COMPLETE target 2026-12-07T01:55:07+08:00
""")
            entry=cost.boundaries([log],["target"])["target"]
            self.assertEqual([a["seconds"] for a in entry["attempts"]],[None,None,7.])
            self.assertEqual(entry["bounded_seconds"],7.)
            self.assertIsNone(entry["total_queue_seconds"])
            log.write_text("START target 2026-12-07T01:00:00\n")
            with self.assertRaisesRegex(ValueError,"timezone"):
                cost.boundaries([log],["target"])

    def test_unique_forward_images_and_reverse_sweeps_are_distinct(self):
        work=cost.useful_work(40,([20]*40,[20]*40),160,True,4480,39,40)
        self.assertEqual(sum(x["fresh_full_generations"] for x in work.values()),200)
        self.assertEqual(work["local_secant"]["fresh_full_generations"],0)
        self.assertEqual(work["local_secant"]["denoiser_reverse_steps"],800)
        self.assertEqual(work["local_secant"]["local_endpoint_projections"],4480)
        self.assertEqual(work["local_secant"]["fresh_image_side_vjp_evaluations"],1)
        self.assertEqual(work["full_ste"]["terminal_extra_reverse_sweeps"],0)
        self.assertEqual(work["physical_fd"]["shared_center_pngs_read"],40)
        with self.assertRaisesRegex(ValueError,"endpoint"):
            cost.useful_work(40,([20]*40,[20]*40),160,False,4480,39,40)
        with self.assertRaisesRegex(ValueError,"20-step"):
            cost.useful_work(40,([20]*40,[19]*40),160,True,4480,39,40)

    def test_stage_wide_search_counts_and_deployment_latencies_have_separate_units(self):
        import plot_fid_latency as plot
        import pixart_trajectory_panel as panel
        import pixart_kv_fid_search as grid
        rows=[dict(id=str(i),filename=str(i),category=str(i%10),seed=i) for i in range(400)]
        panels={"search":rows[:100],"confirm":rows}
        spec={"panels":{k:{"manifest":k} for k in panels}}
        with TemporaryDirectory(dir=cost.ROOT) as tmp, patch.object(panel,"load",return_value=(spec,panels)):
            folder=Path(tmp)/"local"
            directories={"local_secant":folder}
            src=folder/"fit.json"
            write(src,{"advance":True})
            with patch.object(cost,"FOLDERS",directories):
                sf=folder/"search"
                write(sf/"execution.json",dict(manifest="search",generated=["unique"]))
                run=plot.digest(sf/"execution.json")
                for r in panels["search"]:
                    png=sf/"images/unique"/(r["filename"]+".png")
                    write(png,"fixture")
                    write(sf/"rows"/(r["filename"]+".json"),
                          dict(id=r["id"],seed=r["seed"],run=run,images={"unique":plot.digest(png)}))
                write(sf/"selection.json",dict(n=100,new_images=100,fit=plot.digest(src),run=run,winner="local_025",status="measured"))
                cf=folder/"confirm"
                write(cf/"execution.json",dict(manifest="confirm"))
                run=plot.digest(cf/"execution.json")
                roles=["local","grid_center","full","finite_difference"]
                physical=dict(zip(roles,["c","b","c","b"],strict=True))
                arms=["local","grid_center"]
                seconds={"local":1.5,"grid_center":1.6}
                write(cf/"latency.json",dict(run=run,order=grid.timing_order(rows,arms),warmup=3,timed=10,
                       samples={a:[dict(id=r["id"],seed=r["seed"],seconds=sec) for r in rows[3:13]]
                               for a,sec in seconds.items()},median_seconds=seconds))
                write(cf/"completion.json",dict(n=400,selection=plot.digest(sf/"selection.json"),run=run,status="measured",
                      physical=physical,latency_sha256=plot.digest(cf/"latency.json")))
                data=cost.downstream({"local_gate":True})["local_secant"]
                self.assertEqual(data["search"]["fresh_full_generations"],100)
                self.assertEqual(data["deployment"]["median_seconds_per_image"],
                                 dict(local=1.5,grid_center=1.6,full=1.5,finite_difference=1.6))

    def test_assembled_report_binds_per_row_work_and_gate(self):
        import plot_fid_latency as plot
        import plot_pixart_local_secant as local_plot
        import plot_pixart_secant as fd_plot
        import pixart_secant_trajectory as latents
        import pixart_trajectory_panel as panel
        with TemporaryDirectory(dir=cost.ROOT) as tmp, ExitStack() as mocks:
            root=Path(tmp)
            folders={k:root/k for k in cost.FOLDERS}
            orig,fd,local=folders.values()
            c=root/"captures"
            for name,path in [("FOLDERS",folders),("PIX",root),("PARENT",orig),("FD",fd),("LOCAL",local)]:
                mocks.enter_context(patch.object(cost,name,path))
            mocks.enter_context(patch.object(latents,"OUT",c))
            rows=[dict(filename=f"im{i}",id=str(i),seed=i) for i in range(40)]
            stages={"fit":rows}
            methods=cost.markers()
            write(methods["full_ste"],dict(n=40,features="x"))
            steps={"steps":[{"step":k} for k in range(20)],"per_step_gains":[0]*20}
            for i,r in enumerate(rows):
                stem=r["filename"]
                trace=orig/"fit/captures"/(stem+".pt")
                png=orig/"fit/images"/(stem+".png")
                write(trace,{"fixture":i})
                write(png,"PNG fixture")
                source={"trace":plot.digest(trace),"png":plot.digest(png),"seed":i,"id":r["id"]}
                write(orig/"fit/rows"/(stem+".json"),source)
                write(orig/"fit/gradients"/(stem+".json"),dict(**source,trajectory_audit=steps))
                if i<39:
                    write(local/"image_cotangents"/(stem+".pt"),i)
                write(local/"gradients"/(stem+".json"),dict(reused_image_vjp=i<39,trajectory=steps,
                                                           local={"physical_endpoint_calls":112}))
            spec=dict(center=[.5,.5],panels={"fit":{"manifest":"m"}})
            diagnostic=dict(n=40,physical=[1.,0.],real_features="r",cotangents="c",local_vs_physical=-.4,
                            original_vs_physical=.2,fid=128.,advance=False)
            fd_data=dict(probe_images=160,reused_center_images=True,components={"fid_secant":[1.,0.]},
                         center_archive="ca",endpoint_archives={"k_minus":"e1"})
            write(methods["local_secant"],dict(local_projections=4480,reused_image_vjps=39,new_full_generations=0))
            arms=list(fd_plot.fd.PROBES)
            write(fd/"fit/execution.json",dict(arms=arms,physical={k:k for k in arms}))
            write(c/"design.json",dict(design={"physical_points":{k:[0,0] for k in arms}}))
            write(c/"capture.json",dict(n=40,run="run",arms=arms,capture_sha256="samples",design_sha256=plot.digest(c/"design.json")))
            write(methods["physical_fd"],dict(run="run",trajectory_capture_sha256=plot.digest(c/"capture.json")))
            write(fd/"implementation.json",{})
            mocks.enter_context(patch.object(panel,"load",return_value=(spec,stages)))
            mocks.enter_context(patch.object(local_plot,"direction",return_value=diagnostic))
            mocks.enter_context(patch.object(fd_plot,"gradient_evidence",return_value=(None,fd_data)))
            mocks.enter_context(patch.object(latents,"checked_ids",return_value="samples"))
            result=cost.fit_ledger([])
            self.assertEqual(result["shared"]["image_cotangent_archives"],39)
            self.assertEqual(result["physical_probes"]["trajectory_arrays"],160)
            self.assertFalse(result["local_gate"])
            self.assertIn("Local FID40 direction gate: closed",cost.markdown(result,{}))
            self.assertIsNone(result["methods"]["local_secant"]["queue"]["total_queue_seconds"])
            bad=local/"gradients/im39.json"
            write(bad,dict(cost.read(bad),reused_image_vjp=True))
            with self.assertRaisesRegex(ValueError,"Missing reused center"):
                cost.fit_ledger([])


if __name__=="__main__":
    unittest.main()
