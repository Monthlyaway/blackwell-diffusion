"""CPU regressions for measured FID line proposals, deployment aliases and conditional final reuse."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import plot_fid_latency as plot
import plot_pixart_line as chart
from plot_deployment_summary import panel_rows
from test_plot_pixart_masked_kv import save

line,final=chart.line,chart.final


class LineReportTests(unittest.TestCase):
    def setUp(self):
        self.ctx=ExitStack()
        self.addCleanup(self.ctx.close)
        self.root=Path(self.ctx.enter_context(TemporaryDirectory(dir=plot.ROOT)))
        for module,folder in ((line,"line"),(final,"final"),(final.peer,"peer"),(final.peer.full,"full"),
                              (final.peer.previous,"gridfinal"),(line.parent,"parent"),(line.poll,"poll")):
            self.ctx.enter_context(patch.object(module,"OUT",self.root/folder))
        self.points,self.intervals,self.pending,self.rejected=[],[],[],[]
        self.metrics=plot.FeatureMetrics(self.root)

    def collect400(self):
        self.pending.clear()
        return chart.collect400(plot,self.points,self.intervals,self.pending)

    def collect5000(self,ordinary):
        self.pending.clear()
        return chart.collect5000(plot,self.metrics,ordinary,self.points,self.intervals,self.pending,self.rejected)

    def test_replay_is_read_only_including_transitive_writes_and_timing(self):
        path=self.root/"record.json"
        save(path,dict(value=2))
        timestamp=path.stat().st_mtime_ns
        with chart.archived():
            line.record(path,dict(value=2),immutable=True)
            self.assertEqual(path.stat().st_mtime_ns,timestamp)
            with self.assertRaisesRegex(ValueError,"changed frozen receipt"):
                line.parent.record(path,dict(value=1))
            with self.assertRaisesRegex(ValueError,"changed frozen receipt"):
                line.poll.store_result(self.root/"missing.json",{})
            with self.assertRaisesRegex(ValueError,"missing generation"):
                line.parent.runtime()
            with self.assertRaisesRegex(ValueError,"missing generation"):
                line.save_tensors(self.root/"missing.pt",{})
            with self.assertRaisesRegex(ValueError,"archived line-search timing"):
                line.grid.benchmark(self.root,None,[],[],"run")
        self.assertEqual(sorted(p.name for p in self.root.iterdir()),["record.json"])

    def test_missing_panels_and_fit_or_search_alone_never_draw_a_deployment_point(self):
        self.assertIsNone(self.collect400())
        self.assertEqual(self.pending[0]["missing"],[plot.rel(line.OUT/"fit.json")])
        self.assertIsNone(self.collect5000(None))
        self.assertEqual(self.pending[0]["missing"],[plot.rel(final.OUT/"selection.json")])
        save(final.OUT/"selection.json",{})
        self.assertIsNone(self.collect5000(None))
        self.assertEqual(self.pending[0]["missing"],[plot.rel(final.OUT/"completion.json")])
        self.wire400()
        audit=self.collect400()
        self.assertNotIn("search",audit)
        self.assertIn("40 training prompts"," ".join(chart.notes(audit,None,None)))
        self.assertEqual(self.pending[0]["missing"],[plot.rel(line.OUT/"search/selection.json")])
        self.write_search()
        audit=self.collect400()
        self.assertNotIn("confirmation",audit)
        self.assertEqual(audit["search"]["n"],100)
        self.assertEqual(audit["fit"]["fit_n"],40)
        self.assertIn("FID100"," ".join(chart.notes(audit,None,None)))
        self.assertEqual(self.pending[0]["missing"],[plot.rel(line.OUT/"confirm/completion.json")])
        self.assertFalse(self.points or self.intervals)

    def wire400(self):
        rows=[dict(id=str(i),category="one") for i in range(400)]
        spec=dict(panels=dict(confirm=dict(manifest="manifest")))
        panels=dict(fit=rows[:40],search=rows[:100],confirm=rows)
        self.ctx.enter_context(patch.object(line,"load",return_value=(spec,panels)))
        self.ctx.enter_context(patch.object(line,"register",return_value="protocol"))
        self.ctx.enter_context(patch.object(line,"bind",return_value="impl"))
        self.ctx.enter_context(patch.object(line,"fit"))
        self.ctx.enter_context(patch.object(line,"validated_fit",side_effect=lambda _:plot.read(line.OUT/"fit.json")))
        self.verify=self.ctx.enter_context(patch.object(line,"evaluate"))
        save(line.OUT/"fit.json",dict(fit_n=40,real_n=2500,center_fid=6.,prior_fid=5.,prior_gains=[.5,.4],
             gains=[.5,.3],fid=4.,physical="new",stop_reason="boundary",observations=[],new_images=40,
             reverse_sweeps=0,packed_sha256="pack",proposals=[dict(point=[.5,.3],fid=4.,accepted=True)]))
        self.roles=list(line.EVAL_ROLES)
        self.physical={a:"hash_"+a for a in self.roles}
        self.scores={a:dict(fid=float(i+10)) for i,a in enumerate(self.roles)}

    def write_search(self):
        save(line.OUT/"search/selection.json",dict(n=100,winner=line.LINE,gains=[.5,.3],scores=self.scores,
             physical=self.physical,new_images=100))

    def test_open_fit_reports_verified_proposals_and_leaves_next_trial_alone(self):
        self.wire400()
        (line.OUT/"fit.json").unlink()
        folder=line.OUT/"fit"
        save(line.poll.OUT/"fit.json",dict(physical={"center":"c","endpoint":"e"}))
        save(folder/"execution.json",dict(physical={line.gain_name([.5,.25]):"a",line.gain_name([.5,.125]):"b"}))
        marker=folder/"trial_00/score.json"
        digest=save(marker,dict(fid=3.5))
        def fit_impl(*args):
            def read_existing(point,idx,kind):
                self.assertEqual(idx,0)
                return plot.read(marker)["fid"]
            line.walk([.5,.5],[.5,.375],6.,4.,read_existing)
        line.fit.side_effect=fit_impl
        progress=self.collect400()
        self.assertEqual(progress["fit_progress"]["proposals"],[dict(point=[.5,.25],kind="continue",fid=3.5,
            accepted=True,reused=False,source=plot.rel(marker),sha256=digest)])
        self.assertIn("fit is still open"," ".join(chart.notes(progress,None,None)))
        self.assertFalse(self.points or self.intervals or (folder/"trial_01").exists())
        save(folder/"trial_03/score.json",dict(fid=2.))
        with self.assertRaisesRegex(ValueError,"outside the observed training trajectory"):
            self.collect400()

    def confirm400(self,alias):
        self.wire400()
        self.write_search()
        if alias:
            self.physical[line.LINE]=self.physical[line.PRIOR]
            self.scores[line.LINE]=self.scores[line.PRIOR]
        times={a:1.5 for a in self.roles}
        clock=self.root/"clock.json"
        sha=save(clock,dict(samples={a:[dict(seconds=s)]*10 for a,s in times.items()},median_seconds=times))
        arms={a:(line.PRIOR if alias and a==line.LINE else a) for a in self.roles}
        timer=dict(scope="prior" if alias else "new",session="clockrun",path=plot.rel(clock),
                   sha256=sha,arm=arms,seconds=times,new_timed_calls=0 if alias else 40)
        sources={a:dict(features=plot.rel(self.root/(a+".npz")),feature_sha256=self.physical[a]) for a in self.roles}
        ctrls={a:dict(full=dict(delta=dict(fid=-.3)),intervals=dict(fid=dict(approximate_t95=[-.5,.1])))
               for a in (line.CENTER,line.PRIOR,line.FD)}
        save(line.OUT/"confirm/completion.json",dict(n=400,gains=[.5,.3],physical=self.physical,scores=self.scores,
            timing=timer,new_images=0 if alias else 400,reference_sha256="ref",sources=sources,contrasts=ctrls))
        audited=self.collect400()["confirmation"]
        self.assertEqual([v.args[0] for v in self.verify.call_args_list],["search","confirm"])
        self.assertIs(audited["novel_point"],not alias)
        self.assertEqual(audited["aliases"],[line.PRIOR] if alias else [])
        self.assertEqual(len(self.points),0 if alias else 4)
        if not alias:
            self.assertEqual(len(self.intervals),3)
            self.assertEqual({r["baseline"] for r in self.intervals if r["primary"]},{line.PRIOR})
            self.assertTrue(all(r["protocol"]==chart.PANEL and r["count"]==400 and r["calls"]==10 for r in self.points))
            self.assertTrue(all(r["approximate_t95"]==[-.5,.1] for r in self.intervals))
            self.assertEqual(panel_rows(self.points,"pixart"),self.points)

    def test_novel_ordinary400_point_and_all_paired_intervals(self):
        self.confirm400(False)

    def test_prior_poll_alias_reuses_point_and_timing(self):
        self.confirm400(True)
        self.assertFalse(self.intervals)

    def wire_gate(self,status):
        a,b,c=line.LINE,final.BASE,final.CENTER
        ids={b:"base",c:"center",line.PRIOR:"poll"}
        ids[a]=ids[line.PRIOR] if status=="inherited" else "candidate"
        fids={b:6.,c:5.,line.PRIOR:4.,a:4.5 if status=="not_advanced" else 3.}
        if status=="inherited":
            fids[a]=fids[line.PRIOR]
        sha=save(self.root/"latency.json",{})
        timing=dict(path=plot.rel(self.root/"latency.json"),sha256=sha,session="session",seconds={k:1.5 for k in fids})
        src=[line.OUT/k for k in ("fit.json","search/execution.json","search/selection.json","confirm/execution.json","confirm/completion.json")]
        src+=[line.poll.OUT/"confirm/completion.json"]
        for p in src:
            save(p,{})
        p=line.parent.OUT/"confirm/completion.json"
        save(p,dict(roles={b:b,c:c},scores={k:{"fid":fids[k]} for k in (b,c)},feature_sha256={"reference":"ref"}))
        fit=line.poll.OUT/"fit.json"
        save(fit,dict(winner_physical="poll40"))
        hashes={b:ids[b],c:ids[c],"physical":ids[a]}
        self.ctx.enter_context(patch.object(line.parent,"packed_weights",return_value=(None,None,hashes)))
        compared={b:ids[b],c:ids[c],line.PRIOR:ids[line.PRIOR],"prior_fid40_endpoint":"poll40"}
        gains=[.5,.3]
        first=save(final.OUT/"protocol.json",{})
        aliases=[line.PRIOR] if status=="inherited" else []
        d=dict(sources=final.peer.lock_files([*src,p,fit,self.root/"latency.json"]),packed=hashes,compared_physical=compared,
               implementation="impl",protocol=first,status=status,advance=status=="advanced",aliases=aliases,
               fid400=fids,seconds400=timing["seconds"],matched_timing={k:timing[k] for k in ("path","sha256","session")},
               gains=gains,search_winner=a,reference400="ref")
        selection=save(final.OUT/"selection.json",d)
        self.ctx.enter_context(patch.object(final,"bound",return_value="impl"))
        if status!="advanced":
            save(final.OUT/"completion.json",dict(status=status,n=0,new_images=0,aliases=aliases,
                                                  protocol_sha256=first,selection_sha256=selection))
        ordinary=dict(confirmation=dict(gains=gains,physical=ids,fid=fids,timing=timing,reference_sha256="ref"),
                      search=dict(winner=a))
        return ordinary,d,dict(center=[.5,.5])

    def closed(self,status):
        ordinary,d,spec=self.wire_gate(status)
        self.ctx.enter_context(patch.object(final,"register",return_value=({},spec,{},[])))
        with patch.object(chart,"final_report",side_effect=AssertionError("opened final images behind closed gate")):
            audit=self.collect5000(ordinary)
        self.assertEqual((audit["status"],audit["n"],audit["new_images"],self.points,self.intervals),(status,0,0,[],[]))
        self.assertEqual(self.rejected[0]["n"],0)
        p=final.OUT/"selection.json"
        tampered=dict(d,sources={})
        tampered_sha=save(p,tampered)
        comp=final.OUT/"completion.json"
        save(comp,dict(plot.read(comp),selection_sha256=tampered_sha))
        with self.assertRaisesRegex(ValueError,"promotion differs"):
            self.collect5000(ordinary)

    def test_inherited_final_has_zero_samples_and_no_point(self):
        self.closed("inherited")

    def test_failed_gate_has_zero_samples_and_no_point(self):
        self.closed("not_advanced")

    def final_case(self,fresh,distinct_other):
        ordinary,d,spec=self.wire_gate("advanced")
        rows=[dict(id=str(i),category="one",seed=i) for i in range(5000)]
        groups=line.groups(rows)
        plan=dict(n=5000,groups=line.objhash(groups.tolist()),ids=line.objhash([r["id"] for r in rows]),
                  final_manifest_sha256=save(self.root/"manifest.json",rows),scorer={},settings={},references="ref")
        self.ctx.enter_context(patch.object(final,"register",return_value=(plan,spec,{},rows)))
        roles=final.peer.ROLES
        packed=dict(d["packed"])
        def absolute_weights(pts):
            by_role={a:"other" if a==final.OTHER else packed[a] for a in pts}
            return by_role,{a:a for a in pts},by_role
        line.parent.packed_weights.side_effect=absolute_weights
        x=np.random.default_rng(37).normal(size=(5000,3)).astype(np.float32)
        banks={a:x+(i+1)*.1 for i,a in enumerate(roles)}
        banks["reference"]=x
        def source(a):
            path=self.root/(a+".npy")
            np.save(path,banks.get(a,x+.8))
            return dict(path=plot.rel(path),archive=plot.digest(path),generation="fixture")
        sources={a:source(a) for a in banks}
        curves=[final.peer.previous.gaussian_scores({a:banks[a] for a in roles},x,index)
                for index in [slice(None),*(groups!=i for i in range(10))]]
        reused={a:[r[a] for r in curves] for a in roles if a!="physical" or not fresh}
        other=dict(physical="other" if distinct_other else packed["physical"],gains=[.4,.3] if distinct_other else d["gains"],
                   source=source("other") if distinct_other else sources["physical"],
                   scores=[dict(fid=.8)]*11 if distinct_other else reused["physical"])
        save(final.peer.OUT/"selection.json",dict(winner="observed_poll"))
        save(final.peer.OUT/"confirmation.json",{})
        save(final.peer.previous.OUT/"confirmation.json",{})
        mids=dict.fromkeys(roles,1.5)
        def clockfile(path,arms,run):
            return save(path,dict(run=run,warmup=3,timed=10,order=line.grid.timing_order(rows,arms),
                samples={a:[dict(id=r["id"],seed=r["seed"],seconds=1.5) for r in rows[3:13]] for a in arms},
                median_seconds={a:1.5 for a in arms}))
        old_clock=final.peer.OUT/"latency.json"
        old_sha=clockfile(old_clock,list(roles),"prior")
        clock=dict(path=plot.rel(old_clock),sha256=old_sha,run="prior",arms={a:a for a in roles},median_seconds=mids,reused=True)
        def peer_sources(*args):
            keys=[a for a in banks if a!="physical" or not fresh]
            return {a:banks[a] for a in keys},dict(reused),{a:sources[a] for a in keys},None if fresh else clock,{},other
        self.ctx.enter_context(patch.object(final,"compare_peer",side_effect=peer_sources))
        self.ctx.enter_context(patch.object(final,"own_features",return_value=(banks["physical"],sources["physical"])))
        with ExitStack() as writer:
            writer.enter_context(patch.object(line.parent,"runtime"))
            if fresh or distinct_other:
                writer.enter_context(patch.object(line.grid,"Deployment",return_value=object()))
                writer.enter_context(patch.object(line.grid,"OUT",self.root/"grid_model"))
                save(line.grid.OUT/"protocol.json",{})
                save(final.peer.full.OUT/"protocol.json",dict(spec=dict(grid_implementation="native")))
                writer.enter_context(patch.object(line.grid,"bind",return_value="native"))
                writer.enter_context(patch.object(line.grid,"complete_references",return_value="ref"))
                def write_clock(folder,deployment,cohort,arms,run):
                    clockfile(folder/"latency.json",arms,run)
                    return dict.fromkeys(arms,1.5)
                writer.enter_context(patch.object(line.grid,"benchmark",side_effect=write_clock))
            final.evaluate(plan,spec,{},rows,d)
        self.assertEqual(self.collect5000(ordinary)["same_existing_measurement"],not (fresh or distinct_other))
        self.assertFalse(self.pending or self.rejected)
        if fresh or distinct_other:
            self.assertEqual(len(self.points),5)
            self.assertEqual(len(self.intervals),4)
            self.assertEqual([r["baseline"] for r in self.intervals if r["primary"]],[final.CENTER])
            self.assertEqual(self.points[0]["timing_sha256"],plot.digest(final.OUT/"latency.json"))
            self.assertEqual(plot.read(final.OUT/"confirmation.json")["new_images"],5000 if fresh else 0)
            lower_priority=[dict(self.points[0],protocol=k) for k in ("pixart_physical5000",chart.PANEL)]
            self.assertEqual(panel_rows([*lower_priority,*self.points],"pixart"),self.points)
        else:
            self.assertFalse(self.points or self.intervals)
        # Updating an enclosing digest cannot make a modified paired score reproduce.
        report=final.OUT/"confirmation.json"
        result=plot.read(report)
        result["deleted_scores"][3]["physical"]["fid"]+=1.
        changed=save(report,result)
        seal=final.OUT/"completion.json"
        save(seal,dict(plot.read(seal),confirmation_sha256=changed))
        with self.assertRaisesRegex(ValueError,"measurements disagree"):
            self.collect5000(ordinary)

    def test_fully_reused_final_has_provenance_and_no_new_measurement(self):
        self.final_case(False,False)

    def test_fresh_final_writes_and_reads_fid_and_compares_distinct_peer(self):
        self.final_case(True,True)

    def test_new_cotiming_can_pair_two_inherited_distinct_candidates(self):
        self.final_case(False,True)


if __name__=="__main__":
    unittest.main()
