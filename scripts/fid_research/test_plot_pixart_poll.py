"""CPU report checks for provenance, timing reuse, abstention and fixed plot priority."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import plot_fid_latency as plot
import plot_pixart_poll as chart
from plot_deployment_summary import panel_rows
import test_pixart_poll_winner as policy_fixtures

poll=chart.poll


class TestPollReport(unittest.TestCase):
    def fixture(self):
        f=policy_fixtures.TestPollWinner()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.metrics=plot.FeatureMetrics(f.root)
        f.mock(plot,"rel",side_effect=lambda p:str(Path(p).relative_to(f.root)))
        return f

    def test_fit_only_reports_posthoc_choice_but_no_holdout(self):
        f=self.fixture()
        src=f.fd/"fit/completion.json"
        raw=poll.read(src)
        raw["real_features"]="ref"
        poll.record(src,raw)
        for d in (f.full,f.fd):
            poll.record(d/"protocol.json",{})
        poll.record(f.fd/"implementation.json",{})
        spec=dict(f.spec,real2500="real",panels=dict(f.spec["panels"],fit={"manifest":"fit"}))
        design=dict(peer_fit=poll.digest(src),original_protocol=poll.digest(f.full/"protocol.json"),
            peer_protocol=poll.digest(f.fd/"protocol.json"),peer_implementation=poll.digest(f.fd/"implementation.json"),
            panels=spec["panels"],scorer=spec["scorer"],real_fit_panel="real",center=f.center,
            candidate_order=list(poll.OPTIONS),probe_h=poll.fd.H,real_fit_n=2500,fit_n=40,timing_of_design="post-fit, prospective query")
        poll.record(f.own/"protocol.json",dict(design=design))
        p=f.own/"protocol.json"
        poll.record(f.own/"implementation.json",dict(protocol=poll.digest(p),sources={plot.rel(p):poll.digest(p)}))
        fit=dict(f.fit,protocol=poll.digest(p),peer_fit=poll.digest(src),real_n=2500,n=40,manifest="fit",
                 center_reference_features="ref",center_feature_archive="ca",endpoint_feature_archives={"a":"sa"},
                 new_images=0,new_reverse_sweeps=0)
        poll.record(f.own/"fit.json",fit)
        source=dict(center_fid=f.scores40[poll.CENTER],endpoint_fids=raw["endpoint_fids"],fit_sha256=poll.digest(src),
                    center_archive="ca",endpoint_archives={"a":"sa"})
        f.mock(chart,"gradient_evidence",return_value=(None,source))
        f.mock(poll,"load",return_value=(spec,dict(f.panels,fit=f.rows[:40])))
        points,paired,pending=[],[],[]
        audit=chart.collect(plot,self.metrics,points,paired,pending)
        self.assertEqual((points,paired),([],[]))
        self.assertEqual(pending[0]["missing"],[plot.rel(f.own/"search/selection.json")])
        self.assertIn("after inspecting",chart.notes(audit)[0])
        self.assertIn("registered before",chart.notes(audit)[0])
        self.assertEqual(audit["fit"]["gains"],f.endpoint)
        poll.record(f.own/"fit.json",dict(fit,gains=[0.,0.]))
        with self.assertRaisesRegex(ValueError,"training scores"):
            chart.collect(plot,self.metrics,[],[],[])

    def exercise(self,center):
        f=self.fixture()
        f.spec["panels"]["fit"]={"manifest":"fit"}
        f.mock(poll,"load",return_value=(f.spec,dict(f.panels,fit=f.rows[:40])))
        title=dict(n=40,real_n=2500,winner="v_minus",gains=f.endpoint,physical=f.fit["winner_physical"],scores=f.scores40)
        f.mock(chart,"accepted_fit",return_value=title)
        impl=f.own/"implementation.json"
        poll.record(impl,{})
        _,_,measure,_=f.setup_measurement(.9 if center else .12)
        side_effect=measure.side_effect
        measure.side_effect=lambda folder,rows,arms,run,scorer,deployment=None:side_effect(folder,rows,arms,run,scorer,deployment)
        if center:
            f.peer_clock()
        for stage,rows in f.panels.items():
            poll.evaluate(stage,f.spec,rows,poll.digest(impl))
        done=f.own/"confirm/completion.json"
        end=poll.read(done)
        measure.reset_mock()
        points,paired,pending=[],[],[]
        audit=chart.collect(plot,self.metrics,points,paired,pending)
        info=audit["confirmation"]
        self.assertEqual(pending,[])
        self.assertEqual(info["novel_plot_point"],not center)
        self.assertEqual(set(info["contrasts"]),{poll.CENTER,poll.EXTRAPOLATED})
        self.assertTrue(all(c.kwargs["deployment"] is None for c in measure.call_args_list))
        if center:
            self.assertEqual((points,paired),([],[]))
            self.assertEqual(info["contrasts"][poll.CENTER]["difference"],0.)
            self.assertEqual(info["timing"]["new_timed_calls"],0)
            self.assertIn("identical",chart.notes(audit)[0])
            self.assertEqual(info["timing"]["path"],plot.rel(f.fd/"confirm/latency.json"))
        else:
            self.assertEqual(len(points),3)
            self.assertEqual(len(paired),2)
            self.assertEqual(info["new_images"],400)
            self.assertEqual(info["timing"]["new_timed_calls"],30)
            for row in points:
                pars=json.loads(row["parameters_json"])
                self.assertEqual(pars["packed_sha256"],info["physical"][row["method"]])
                self.assertEqual(row["timing_sha256"],info["timing"]["sha256"])
            for p in ("pixart_secant400","pixart_trajectory400"):
                control=dict(points[0],protocol=p,fid=.01)
                self.assertEqual(panel_rows([control,*points],"pixart"),points)
            for p in ("pixart_local_secant400","pixart_trajectory5000","pixart_masked_kv5000","fresh_final5000"):
                control=dict(points[0],protocol=p,fid=9000.)
                self.assertEqual(panel_rows([control,*points],"pixart"),[control])
            with patch.object(plot.plt.Figure,"text",autospec=True,side_effect=plot.plt.Figure.text) as txt:
                plot.render(points,paired,f.root)
            self.assertIn(chart.TITLE,[c.args[3] for c in txt.call_args_list])
        for edit,error in (
            (dict(timing=dict(end["timing"],new_timed_calls=1000)),"latency source"),
            (dict(sources=dict(end["sources"],poll=dict(end["sources"][poll.POLL],feature_sha256="changed"))),"feature archive"),
            (dict(physical=dict(end["physical"],poll="changed")),"measurement route"),
            (dict(contrasts=dict(end["contrasts"],grid_center=dict(end["contrasts"][poll.CENTER],leave_group_out=[]))),"interval")):
            poll.record(done,dict(end,**edit))
            with self.assertRaisesRegex(ValueError,error):
                chart.collect(plot,self.metrics,[],[],[])
            poll.record(done,end)

    def test_identical_center_shares_existing_fd_point_and_clock(self):
        self.exercise(center=True)

    def test_novel_point_uses_true_timing_and_protocol_priority(self):
        self.exercise(center=False)


if __name__=="__main__":
    unittest.main()
