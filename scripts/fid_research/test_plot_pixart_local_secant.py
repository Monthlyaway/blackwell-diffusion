"""Verify closed gates, gradient evidence, ordinary same-round timing and panel precedence on CPU."""
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import plot_fid_latency as plot
import plot_pixart_local_secant as chart
from plot_deployment_summary import panel_rows
import test_pixart_local_secant_evaluate as fixtures
from test_plot_pixart_masked_kv import save

ev = chart.ev


class TestLocalSecantReport(unittest.TestCase):
    def test_pending_has_no_measured_rows(self):
        with TemporaryDirectory() as tmp, patch.object(ev,"OUT",Path(tmp)), patch.object(plot,"rel",str):
            points,intervals,pending,rejected=[],[],[],[]
            self.assertIsNone(chart.collect(plot,None,points,intervals,pending,rejected))
            self.assertEqual((points,intervals,rejected),([],[],[]))
            self.assertEqual(pending[0]["missing"],[str(Path(tmp)/"fit.json")])

    def fixture(self):
        f=fixtures.LocalEvaluationTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        return f

    def test_fit_gate_closed_reports_zero_and_direction(self):
        f=self.fixture()
        f.fit.update(gradient=[0.,1.],advance=False)
        f.write_fit()
        proof=dict(**f.fit,n=40,fid=119.3,local_vs_physical=0.,original_vs_physical=0.)
        impl=save(f.local/"evaluation_implementation.json",{})
        points,intervals,pending,rejected=[],[],[],[]
        with (patch.object(ev,"load",return_value=(f.spec,{"fit":f.rows})),
              patch.object(chart,"direction",return_value=proof),
              patch.object(ev.parent,"runtime",side_effect=AssertionError("GPU used on closed fit"))):
            ev.evaluate("search",f.spec,f.rows,impl)
            ev.evaluate("confirm",f.spec,f.rows,impl)
            audit=chart.collect(plot,None,points,intervals,pending,rejected)
            self.assertEqual((points,intervals,pending),([],[],[]))
            self.assertEqual((rejected[0]["status"],audit["ordinary_n"]),("fit_gate_closed",0))
            self.assertIn("n=0",chart.notes(audit)[0])
            end=f.local/"confirm/completion.json"
            save(end,dict(plot.read(end),n=400))
            with self.assertRaisesRegex(ValueError,"conflicting evaluation receipt"):
                chart.collect(plot,None,[],[],[],[])

    def test_measured_or_center_gate_from_same_search(self):
        for win_center in (False,True):
            with self.subTest(win_center=win_center):
                self.exercise(win_center)

    def exercise(self,win_center):
        f=self.fixture()
        f.spec["panels"]["fit"]={"manifest":"fit"}
        f.rows=[dict(id=str(i),seed=i,category=str(i%10)) for i in range(400)]
        stages={"fit":f.rows[:40],"search":f.rows[:100],"confirm":f.rows}
        proof=dict(**f.fit,fid=183.0,local_vs_physical=1.,original_vs_physical=0.,n=40)
        impl=save(f.local/"evaluation_implementation.json",{})
        confirm=f.local/"confirm/completion.json"
        points=ev.proposals(f.spec["center"],f.fit["gradient"])
        ctrls={ev.CENTER:points[ev.CENTER],"full":points["local_025"],"finite_difference":points["local_050"]}
        refs={k:f.rng.normal(size=(len(rows),3)) for k,rows in stages.items()}
        def catalog(stage,spec,rows,emb):
            ref=refs[stage]
            x=[0.1,2.,1.] if win_center else [2.,1.,1.3]
            banks={str(tuple(ctrls[a])):(ref+v,f.full/stage,a,stage+"_"+a) for a,v in zip(ev.CONTROLS,x,strict=True)}
            return banks,ref,stage+"_ref",ctrls,{"p":"parent","fd":"finite_difference"}
        def clock(folder,dep,rows,arms,run):
            times={a:1.4+.01*i for i,a in enumerate(arms)}
            schedule=ev.grid.timing_order(rows,arms)
            samples={a:[dict(id=r["id"],seed=r["seed"],seconds=s) for r in rows[3:13]] for a,s in times.items()}
            save(folder/"latency.json",dict(run=run,warmup=3,timed=10,order=schedule,samples=samples,median_seconds=times))
            return times
        with ExitStack() as stack:
            def mock(obj,name,**opt):
                return stack.enter_context(patch.object(obj,name,**opt))
            mock(chart,"direction",return_value=proof)
            mock(ev,"load",return_value=(f.spec,stages))
            mock(ev,"peer_banks",side_effect=catalog)
            mock(ev.parent,"packed_weights",side_effect=f.weights)
            mock(ev.parent,"embeddings",return_value="e")
            mock(ev.parent,"runtime")
            mock(ev.grid,"Deployment")
            mock(ev.grid,"measure",side_effect=AssertionError("unexpected re-generation"))
            mock(ev.grid,"benchmark",side_effect=clock)
            ev.evaluate("search",f.spec,stages["search"],impl)
            ev.evaluate("confirm",f.spec,stages["confirm"],impl)
            rows,paired,pending,rejected=[],[],[],[]
            def collect():
                return chart.collect(plot,plot.FeatureMetrics(f.root),rows,paired,pending,rejected)
            budget=collect()
            self.assertFalse(pending)
            if win_center:
                self.assertEqual((budget["status"],len(rows),len(paired)),("center_won_search",0,0))
                self.assertEqual(rejected[0]["n"],0)
                return
            self.assertEqual((budget["status"],len(rows),len(paired)),("measured",3,3))
            self.assertEqual({r["timing_sha256"] for r in rows},{plot.digest(confirm.parent/"latency.json")})
            self.assertEqual({r["contrast"] for r in paired},{"local_minus_"+k for k in ev.CONTROLS})
            self.assertEqual(json.loads(rows[0]["parameters_json"])["roles"],["local","full"])
            for q in ("pixart_secant400","pixart_trajectory400"):
                peer=dict(rows[0],protocol=q,fid=.001)
                self.assertEqual(panel_rows([peer,*rows],"pixart"),rows)
            for q in ("fresh_final5000","pixart_trajectory5000","pixart_masked_kv5000"):
                peer=dict(rows[0],protocol=q,count=5000,fid=1000.)
                self.assertEqual(panel_rows([*rows,peer],"pixart"),[peer])
            with patch.object(plot.plt.Figure,"text",autospec=True,side_effect=plot.plt.Figure.text) as texts:
                plot.render(rows,paired,f.root)
            self.assertIn(chart.TITLE,[c.args[3] for c in texts.call_args_list])
            end=plot.read(confirm)
            for change,reason in [
                (dict(physical=dict(end["physical"],local="bad")),"frozen local candidate"),
                (dict(sources=dict(end["sources"],local=dict(end["sources"]["local"],feature_sha256="bad"))),"feature archive"),
                (dict(seconds=dict(end["seconds"],local=1.)),"co-timed"),
                (dict(contrasts=dict(end["contrasts"],full=dict(end["contrasts"]["full"],leave_group_out=[]))),"interval")]:
                save(confirm,dict(end,**change))
                with self.assertRaisesRegex(ValueError,reason):
                    collect()
                save(confirm,end)

    def test_direction_sum_matches_shared_rows_and_receipts(self):
        f=self.fixture()
        center=f.spec["center"]
        rows=[dict(id=str(i),filename="prompt"+str(i)) for i in range(40)]
        panels={"fit":{"manifest":"m"}}
        spec=dict(panels=panels,center=center,real2500="real",scorer={})
        parent_protocol=save(f.full/"protocol.json",{})
        fd_protocol=save(f.fd/"protocol.json",{})
        ip=save(f.full/"implementation.json",{})
        ic=save(f.fd/"implementation.json",{})
        fp=save(f.local/"fit_protocol.json",dict(plan=dict(fit_manifest="m",n=40,parent_protocol=parent_protocol,
            physical_protocol=fd_protocol,parent_implementation=ip,physical_implementation=ic,real_training="real",center=center,
            radius=ev.fd.H,scorer={})))
        ep=save(f.local/"evaluation_protocol.json",dict(design=dict(fit_protocol=fp,parent=parent_protocol,
            finite_difference=fd_protocol,panels=panels,center=center,radii=ev.RADII,scorer={})))
        impl=save(f.local/"fit_implementation.json",dict(protocol=fp,sources={plot.rel(f.full/"protocol.json"):parent_protocol}))
        save(f.local/"evaluation_implementation.json",dict(protocol=ep,sources={plot.rel(f.full/"protocol.json"):parent_protocol}))
        old={r["id"]:save(f.full/"fit/gradients"/(r["filename"]+".json"),r) for r in rows}
        original=dict(per_row_receipts=ev.fd.objhash(list(old.values())),features="x",full_gradient=[-.3,.2],fid=105.)
        exact=dict(fid_secant={"components":[1.,-.5]},real_features="r",cotangent_sha256="c")
        old_fit=save(f.full/"fit/completion.json",original)
        fd_fit=save(f.fd/"fit/completion.json",exact)
        run=save(f.local/"fit_execution.json",dict(implementation=impl,physical_fit=fd_fit,original_fit=old_fit,features="x",
            real_features="r",cotangents="c",rows=[r["id"] for r in rows],center=center))
        grads=[[1.,-.25] for _ in rows]
        gh=[save(f.local/"gradients"/(r["filename"]+".json"),dict(run=run,id=r["id"],original_gradient=old[r["id"]],gradient=g))
            for r,g in zip(rows,grads,strict=True)]
        g=np.sum(grads,axis=0).tolist()
        decision=chart.local_fit.compare_directions(g,exact["fid_secant"]["components"],original["full_gradient"])
        fit=dict(run=run,n=40,reference_n=2500,center=center,h=ev.fd.H,fid=105.,gradient=g,physical=exact["fid_secant"]["components"],
                 original_ste=original["full_gradient"],new_full_generations=0,per_row_receipts=ev.fd.objhash(gh),**decision)
        save(f.local/"fit.json",fit)
        with patch.object(chart.local_fit,"check_inputs",return_value=(original,exact,None,None)):
            out=chart.direction(plot,rows,spec)
            self.assertEqual(out["local_vs_physical"],decision["local_vs_physical"])
            save(f.local/"fit.json",dict(fit,local_vs_physical=0.))
            with self.assertRaisesRegex(ValueError,"FID40 promotion"):
                chart.direction(plot,rows,spec)


if __name__=="__main__":
    unittest.main()
