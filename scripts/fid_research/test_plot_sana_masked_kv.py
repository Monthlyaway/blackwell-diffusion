"""CPU regressions for SANA K/V plot provenance, pending panels and physical aliases."""
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

import plot_fid_latency as plot
import plot_sana_masked_kv as reader
import plot_deployment_summary as dashboard
from sana_masked_kv_final5000 import timing_order
from search_gains import record


class ReaderTests(TestCase):
    def test_live_pending_or_fixture(self):
        if any((d/"completion.json").is_file() for d in reader.STUDIES.values()):
            self.skipTest("Live runs have advanced")
        points,paired,pending,rejected=[],[],[],[]
        reader.collect(plot,None,points,paired,pending,rejected)
        self.assertEqual([x["study"] for x in pending],[d.name for d in reader.STUDIES.values()])
        self.assertEqual(points+paired+rejected,[])
        self.assertTrue(all(x["model"]=="sana" and len(x["missing"])==1 for x in pending))

    def test_report_rows_use_the_feature_source_and_the_new_interleaved_timing(self):
        with TemporaryDirectory(dir=plot.ROOT/"artifacts") as temporary:
            root=Path(temporary)
            cohort=[dict(id=f"mj{i}",seed=100+i,category=str(i%10)) for i in range(400)]
            manifest=root/"confirm400.json"; record(manifest,cohort)
            record(root/"selection.json",{"winner":"new"})
            score=root/"confirmation.json"; record(score,{"run":"held"})
            timed=root/"centered/timing/latency.json"
            arms=["baseline","parent","centered_half"]
            medians={"baseline":1.,"parent":1.01,"centered_half":1.02}
            samples={a:[dict(id=r["id"],seed=r["seed"],seconds=medians[a]) for r in cohort[3:13]] for a in arms}
            clock=dict(run="run",warmup=3,timed=10,order=timing_order(cohort,arms),samples=samples,median_seconds=medians)
            record(timed,clock)
            fids={"baseline":20.,"parent":19.,"centered_half":18.}
            measurements={}
            for a in arms:
                # The centered study scores the archived parent images and times all three arms together.
                path=root/("centered" if a=="centered_half" else "masked")/"features"/(a+".npz")
                path.parent.mkdir(parents=True,exist_ok=True)
                np.savez(path,features=np.array([fids[a]]))
                measurements[a]=dict(path=path,feature_sha256=plot.digest(path),fid=fids[a],physical="packed-"+a,
                                     gains=[.5,1.],label=a,style="stable")
            aliases=dict(baseline="baseline",parent="parent",selected="centered_half",centered_half="centered_half")
            verified=dict(clock_run="run",selection_sha256=plot.digest(root/"selection.json"),latency_sha256=plot.digest(timed),
                          times={a:medians[k] for a,k in aliases.items()},
                          contrasts={role:dict(delta=18.-fids[role],approximate_t95=[-3.,0.]) for role in ("baseline","parent")})
            def build():
                points,intervals=[],[]
                reader.publish(plot,reader.CENTERED,cohort,manifest,root,timed,aliases,measurements,verified,points,intervals)
                return points,intervals
            rows,intervals=build()
            self.assertEqual([r["fid"] for r in rows],[20.,19.,18.])
            self.assertEqual([r["calls"] for r in rows],[10]*3)
            self.assertEqual(rows[1]["feature_path"],plot.rel(measurements["parent"]["path"]))
            self.assertEqual(rows[1]["timing_source"],plot.rel(timed))
            self.assertEqual(json.loads(rows[2]["parameters_json"])["roles"],["selected","centered_half"])
            self.assertEqual([r["primary"] for r in intervals],[True,False])
            with patch.dict(verified,selection_sha256="wrong"), self.assertRaises(ValueError):
                build()
            with patch.dict(verified["times"],parent=5.), self.assertRaises(ValueError):
                build()
            with patch.dict(measurements["parent"],feature_sha256="wrong"), self.assertRaises(ValueError):
                build()
            clock["samples"]["parent"][0]["seed"]+=1
            record(timed,clock)
            with patch.dict(verified,latency_sha256=plot.digest(timed)), self.assertRaises(ValueError):
                build()

    def test_centered_ingestion_reuses_parent_features_and_verifies_new_timing_binding(self):
        with TemporaryDirectory(dir=plot.ROOT/"artifacts") as tmp, ExitStack() as stack:
            parent=Path(tmp)/"parent"; root=Path(tmp)/"centered"
            stack.enter_context(patch.object(reader.final,"PARENT",parent))
            stack.enter_context(patch.object(reader.centered,"OUT",root))
            rows=[dict(id=f"r{i}",seed=i,category=str(i%10)) for i in range(400)]
            record(parent/"confirm400.json",rows)
            record(parent/"confirmation.json",{})
            record(root/"fid_protocol.json",{})
            src={"gpu":"NVIDIA GeForce RTX 5090","embeddings_sha256":"emb","references_sha256":"ref"}
            record(parent/"confirm400/execution.json",src)
            ids={"baseline":"base-sha","parent":"parent-sha","centered_half":"center-sha","centered_full":"other-sha"}
            pts={"parent":("parent",(1.,0.)),"centered_half":("centered",(.5,0.)),"centered_full":("centered",(1.,0.))}
            pick={"winner":"centered_half","gains":[.5,0.]}
            record(root/"selection.json",pick)
            old_keys=[reader.final.BASE,"k4_v0"]
            physical=dict(zip(old_keys,(ids["baseline"],ids["parent"])))
            rng=np.random.default_rng(7); ref=rng.normal(size=(len(rows),3))
            banks_old={"reference":ref,old_keys[0]:ref+1.,old_keys[1]:ref+.8}
            banks_new={"reference":ref,"centered_half":ref+.6}
            def report(folder,banks):
                feature={}
                for a,b in banks.items():
                    path=folder/"features"/(a+".npz");path.parent.mkdir(parents=True,exist_ok=True)
                    np.savez(path,features=b)
                    feature[a]=plot.digest(path)
                return dict(feature_sha256=feature,run=folder.parent.name,
                            scores={a:plot.fid_terms(b,ref) for a,b in banks.items() if a!="reference"})
            b0=report(parent/"confirm400",banks_old)
            b1=report(root/"confirm400",banks_new)
            keys=["baseline","parent","centered_half"]
            median={a:1+i*.005 for i,a in enumerate(keys)}
            bind=dict(src,implementation_sha256=plot.digest(root/"fid_protocol.json"),selection_sha256=plot.digest(root/"selection.json"),
                      parent_confirmation_sha256=plot.digest(parent/"confirmation.json"))
            ex=dict(bind,arms=keys,physical={a:ids[a] for a in keys})
            record(root/"timing/execution.json",ex)
            clock=dict(run=plot.digest(root/"timing/execution.json"),order=timing_order(rows,keys),warmup=3,timed=10,median_seconds=median,
                       samples={a:[dict(id=r["id"],seed=r["seed"],seconds=median[a]) for r in rows[3:13]] for a in keys})
            record(root/"timing/latency.json",clock)
            scores,values,proofs={},{},{}
            reader.centered.retain(scores,values,proofs,parent/"confirm400",physical,banks_old,b0)
            reader.centered.retain(scores,values,proofs,root/"confirm400",{"centered_half":ids["centered_half"]},banks_new,b1)
            groups=reader.study.groups(rows)
            result=dict(n=len(rows),roles={a:ids[a] for a in keys},selected=pick["winner"],gains=pick["gains"],
                        selection_sha256=bind["selection_sha256"],parent_confirmation_sha256=bind["parent_confirmation_sha256"],
                        group_assignments_sha256=reader.study.objhash(groups.tolist()),median_seconds=median,
                        features={a:proofs[ids[a]] for a in keys},scores={a:scores[ids[a]] for a in keys},new_confirmation_images=400,
                        latency_sha256=plot.digest(root/"timing/latency.json"),advance=True,
                        candidate_minus={a:reader.study.paired_estimates(values[ids[pick["winner"]]],values[ids[a]],ref,groups)
                                         for a in ("baseline","parent")})
            record(root/"confirmation.json",result)
            record(root/"completion.json",dict(status="measured",n=400,advance=True,confirmation_sha256=plot.digest(root/"confirmation.json"),
                                               selection_sha256=bind["selection_sha256"]))
            impl={"physical_sha256":{reader.final.BASE:ids["baseline"]}}
            stack.enter_context(patch.object(reader.centered,"prepare",return_value=([],rows,None,None,impl,{})))
            stack.enter_context(patch.object(reader.centered,"search_fid",return_value=(pick,pts,{a:v for a,v in ids.items() if a!="baseline"})))
            stack.enter_context(patch.object(reader.centered,"execution",return_value=(dict(bind,arms=["centered_half"]),banks_new,b1)))
            args=(plot,SimpleNamespace(values={}),[],rows,impl,({"packed_sha256":physical},banks_old,b0))
            points,intervals=[],[]
            reader.centered_panel(*args,points,intervals)
            self.assertEqual([p["method"] for p in points],keys)
            self.assertEqual([p["feature_path"] for p in points],[proofs[ids[k]]["feature"] for k in keys])
            record(root/"timing/execution.json",dict(ex,parent_confirmation_sha256="other parent"))
            with self.assertRaisesRegex(ValueError,"timing"):
                reader.centered_panel(*args,[],[])

    def test_verified_pair_intervals_bind_features_and_group_order(self):
        rng=np.random.default_rng(42)
        x,y,r=rng.normal(size=(3,40,3))
        group=np.tile(np.arange(10),4)
        expected=reader.study.paired_estimates(x,y,r,group)
        metrics=SimpleNamespace(values={})
        args=(metrics,{"x":x,"y":y},{"x":"sha-x","y":"sha-y"},"x","y",("sha-real",r),group,"sha-group")
        result=reader.pair400(*args,expected)
        self.assertAlmostEqual(result["delta"],expected["full"]["delta"]["fid"])
        self.assertEqual(len(metrics.values),1)
        expected["intervals"]["fid"]["delete_group_se"]+=1.
        with self.assertRaises(ValueError):
            reader.pair400(*args,expected)

    def test_protocol_priority_separates_parent_centered_and_larger_panels(self):
        rows=[dict(model="sana",protocol=p,method=p,count=400,quality_manifest_sha256="same",ids_sha256="same",steps=20,
                   resolution=1024,calls=10,seconds=1.,fid=1.) for p in (reader.MASKED,reader.CENTERED)]
        self.assertEqual([r["method"] for r in dashboard.panel_rows(rows,"sana")],[reader.CENTERED])
        common=dict(rows[0],protocol="unified_native5000",count=5000,method="common")
        final=dict(common,protocol=reader.FINAL,method="final")
        self.assertEqual(dashboard.panel_rows([*rows,common],"sana"),[common])
        self.assertEqual(dashboard.panel_rows([*rows,common,final],"sana"),[final])

    def test_measured_final_uses_replayed_scores_and_own_two_arm_timing(self):
        with TemporaryDirectory(dir=plot.ROOT/"artifacts") as temp, ExitStack() as stack:
            root=Path(temp)
            cohort=[dict(id=f"f{i}",seed=i,category=str(i%10)) for i in range(5000)]
            manifest=root/"final5000.json";record(manifest,cohort)
            stack.enter_context(patch.object(reader.final,"OUT",root))
            stack.enter_context(patch.object(reader.final,"MANIFEST",manifest))
            stack.enter_context(patch.object(reader.final,"final_rows",return_value=cohort))
            roles={"baseline":"k0_v0","selected":"k2_v4"};arms=list(roles.values())
            decision=dict(advance=True,roles=roles,gains=[.5,1.],packed_sha256={a:"packed-"+a for a in arms})
            record(root/"selection.json",decision);record(root/"protocol.json",{"n":5000})
            end=dict(status="measured",n=5000,selection_sha256=plot.digest(root/"selection.json"),protocol_sha256=plot.digest(root/"protocol.json"))
            medians=dict(zip(arms,(1.,1.02)));run="final-gpu"
            timed=root/"latency.json"
            record(timed,dict(run=run,order=timing_order(cohort,arms),warmup=3,timed=10,median_seconds=medians,
                   samples={a:[dict(id=r["id"],seed=r["seed"],seconds=medians[a]) for r in cohort[3:13]] for a in arms}))
            hashes={}
            for a in ["reference",*arms]:
                loc=root/"ordinary/features"/(a+".npz");loc.parent.mkdir(parents=True,exist_ok=True)
                np.savez(loc,features=np.ones((5000,2)));hashes[a]=plot.digest(loc)
            contrast=dict(delta=-.1,approximate_t95=[-.16,-.04])
            scores={a:dict(fid=f) for a,f in zip(arms,(25.,24.9))}
            data=dict(run=run,roles=roles,selection_sha256=end["selection_sha256"],latency_sha256=plot.digest(timed),
                      ordered_receipts_sha256="receipt",feature_sha256=hashes,scores=scores,median_seconds=medians,
                      contrasts=dict(selected_minus_baseline=contrast))
            record(root/"confirmation.json",data)
            record(root/"completion.json",dict(end,confirmation_sha256=plot.digest(root/"confirmation.json")))
            replay=stack.enter_context(patch.object(reader.final,"run"))
            points,intervals=[],[]
            reader.final_panel(plot,SimpleNamespace(values={}),[decision],points,intervals,[])
            replay.assert_called_once_with("verify")
            self.assertEqual([r["count"] for r in points],[5000,5000])
            self.assertEqual([r["fid"] for r in points],[25.,24.9])
            self.assertEqual(intervals[0]["contrast"],"selected_minus_baseline")
            replay.side_effect=ValueError("altered execution")
            with self.assertRaisesRegex(ValueError,"altered execution"):
                reader.final_panel(plot,SimpleNamespace(values={}),[decision],[],[],[])

    def test_closed_final_has_no_fid_latency_marker(self):
        with TemporaryDirectory(dir=plot.ROOT/"artifacts") as temp:
            root=Path(temp)
            decision={"advance":False}
            record(root/"selection.json",decision); record(root/"protocol.json",{"n":5000})
            record(root/"completion.json",dict(status="not_advanced",n=0,selection_sha256=plot.digest(root/"selection.json"),
                                               protocol_sha256=plot.digest(root/"protocol.json")))
            points,paired,rejected=[],[],[]
            with patch.object(reader.final,"OUT",root):
                reader.final_panel(plot,None,(decision,),points,paired,rejected)
                self.assertEqual(points+paired,[])
                self.assertEqual(rejected[0]["status"],"not_advanced")
                (root/"ordinary").mkdir()
                with self.assertRaises(ValueError):
                    reader.final_panel(plot,None,(decision,),points,paired,rejected)


if __name__=="__main__":
    main()
