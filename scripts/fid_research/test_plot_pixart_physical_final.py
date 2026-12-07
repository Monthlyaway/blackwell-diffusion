"""CPU regressions for final promotion, aliased sources, ordinary FID and shared control timing."""
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import plot_fid_latency as plot
import plot_pixart_physical_final as chart
from plot_deployment_summary import panel_rows
from test_plot_pixart_masked_kv import save

final=chart.final


class TestFinalPhysicalReport(unittest.TestCase):
    def setUp(self):
        self.stack=ExitStack()
        self.addCleanup(self.stack.close)
        self.tmp=TemporaryDirectory(dir=plot.ROOT)
        self.addCleanup(self.tmp.cleanup)
        self.scope=Path(self.tmp.name)
        self.root,self.grid,self.ste=[self.scope/s for s in ("ours","grid","ste")]
        for mod,d in ((final,self.root),(final.previous,self.grid),(final.full,self.ste)):
            self.stack.enter_context(patch.object(mod,"OUT",d))
        self.manifest=self.scope/"manifest.json"
        self.stack.enter_context(patch.object(final.full,"MANIFEST",self.manifest))
        self.metrics=plot.FeatureMetrics(self.scope)

    def collect(self,points):
        delta,pending,rejected=[],[],[]
        audit=chart.collect(plot,self.metrics,points,delta,pending,rejected)
        return audit,delta,pending,rejected

    def test_pending_and_closed_have_no_measured_fid(self):
        p=save(self.root/"protocol.json",{})
        audit,delta,pending,_=self.collect([])
        self.assertIsNone(audit)
        self.assertEqual(pending[0]["missing"],[plot.rel(self.root/"selection.json")])
        d=dict(implementation="i",alias_rule="a",advance=False,winner=None,gains=None,candidates={})
        sh=save(self.root/"selection.json",d)
        with (patch.object(chart,"validated_selection",return_value=({},[],d)),
              patch.object(final,"final_public",side_effect=AssertionError("opened unmeasured final"))):
            _,_,pending,_=self.collect([])
            self.assertEqual(pending[0]["missing"],[plot.rel(self.root/"completion.json")])
            save(self.root/"completion.json",dict(status="not_advanced",n=0,new_images=0,protocol_sha256=p,selection_sha256=sh))
            audit,delta,pending,rejected=self.collect([])
            self.assertEqual((audit["n"],rejected[0]["n"],delta,pending),(0,0,[],[]))
            save(self.root/"execution.json",{})
            with self.assertRaisesRegex(ValueError,"Closed gate"):
                self.collect([])

    def test_selection_replays_fid400_aliases_before_drawing(self):
        p=save(self.root/"protocol.json",{})
        a=save(self.root/"alias_protocol.json",{})
        sha=save(self.root/"implementation.json",dict(protocol=p,aliases=a,sources={plot.rel(self.root/"protocol.json"):p}))
        original=dict(implementation=sha,winner="observed_poll",advance=True)
        chosen=dict(original,frozen_utc="T",final_generation_started=False)
        save(self.root/"selection.json",chosen)
        with (patch.object(final,"register",return_value=({},None,None,[])),patch.object(final,"alias_plan"),
              patch.object(final,"freeze",return_value=original)):
            self.assertEqual(chart.validated_selection(plot)[2],chosen)
            save(self.root/"selection.json",dict(chosen,winner="local_secant"))
            with self.assertRaisesRegex(ValueError,"qualification or alias"):
                chart.validated_selection(plot)

    def test_only_verified_archive_can_supply_fresh_features(self):
        folder=self.root/"ordinary"
        rows=[dict(id="1",filename="a",seed=1)]
        order={"1":["physical"]}
        image=folder/"images/physical/a.png"
        image.parent.mkdir(parents=True)
        image.write_bytes(b"actual pixels fixture")
        ph=plot.digest(image)
        h=save(folder/"rows/a.json",dict(id="1",seed=1,run="run",order=order["1"],images={"physical":ph}))
        arc=folder/"features/physical.npz"
        arc.parent.mkdir();arc.write_bytes(b"features")
        s=dict(path=plot.rel(arc),generation="run",archive=plot.digest(arc))
        meta=dict(run="run",source="physical",ordered_receipts_sha256=final.parent.objhash([h]))
        with (patch.object(final.grid,"orders",return_value=order),patch.object(final,"read_feature",return_value=("matrix",None)) as reopen):
            self.assertEqual(final.fresh_candidate(rows,"run",{"scorer":"s"},None),("matrix",s))
            self.assertEqual(plot.read(folder/"feature_receipt.json"),dict(meta,source=s,order_sha256=final.parent.objhash(order)))
            self.assertEqual(chart.fresh_features(plot,rows,"run",{"scorer":"s"}),("matrix",s))
            self.assertEqual(reopen.call_args.args[-1],dict(scorer="s",**meta,image_hashes=[ph]))
            image.write_bytes(b"other pixels")
            with self.assertRaisesRegex(ValueError,"Frozen search image"):
                chart.fresh_features(plot,rows,"run",{"scorer":"s"})

    def test_optional_ste_requires_identical_real_feature_values(self):
        roles={"full":"other",**{a:a for a in final.ROLES[1:]}}
        f=self.ste/"ordinary/features/reference.npz"
        f.parent.mkdir(parents=True)
        f.write_bytes(b"alternate archive")
        source_hashes={"reference":plot.digest(f),**{a:"h"+a for a in roles.values()}}
        old=save(self.ste/"confirmation.json",dict(roles=roles,feature_sha256=source_hashes,reuse={"mode":"fresh"}))
        pts=[dict(model="pixart",protocol=chart.STE_PANEL,method=a,score_sha256=old,timing_sha256="oldclock",
                  parameters_json=json.dumps(dict(features_sha256="h"+a,packed_sha256=a))) for a in roles.values()]
        rows=[{"id":"a"}]
        banks={a:{"archive":"different"} for a in ("reference",*final.ROLES)}
        d=dict(full_ste_gate={"advance":True},weights_sha256={"physical":"new"})
        with patch.object(plot,"feature_data",return_value=(np.array(["a"]),np.array([[2.]]),{})):
            self.assertEqual(chart.prior_full(plot,pts,{},d,banks,rows,np.array([[1.]])),(None,False))
            pre,dup=chart.prior_full(plot,pts,{},d,banks,rows,np.array([[2.]]))
            self.assertEqual((pre["method"],dup),("other",False))

    def exercise(self,alias):
        base,center,mixed=final.BASE,final.CENTER,final.MIXED
        roles=list(final.ROLES)
        rows=[dict(id=str(i),category=str(i%10),filename=str(i),seed=i) for i in range(5000)]
        ids=[r["id"] for r in rows]
        lbl=final.parent.groups(rows)
        h=save(self.manifest,rows)
        plan=dict(n=5000,labels_sha256=final.parent.objhash(lbl.tolist()),final_ids_sha256=final.parent.objhash(ids),
                  final_manifest_sha256=h,scorer={},settings={})
        weights={base:"b",center:"c","physical":"p"}
        static={base:[0.,0.],center:[.5,.5],"physical":[.4,.5]}
        fullname="old_full"
        oldrows={"full":fullname,base:base,center:center,mixed:mixed}
        gate=dict(advance=True,weights_sha256={fullname:"p" if alias else "other"},roles=oldrows)
        choice=dict(advance=True,winner="observed_poll",gains=static["physical"],candidates={},implementation="impl",alias_rule="a",
                    roles={a:a for a in roles},weights_sha256=weights,full_ste_gate=gate)
        protocol=save(self.root/"protocol.json",{})
        selection=save(self.root/"selection.json",choice)
        self.stack.enter_context(patch.object(chart,"validated_selection",return_value=(plan,rows,choice)))
        self.stack.enter_context(patch.object(final.parent,"packed_weights",return_value=(None,{a:a for a in weights},weights)))
        ref=np.random.default_rng(807).normal(size=(5000,3)).astype(np.float32)
        all_banks={"reference":ref,**{a:ref+i*.2 for i,a in enumerate(roles,1)}}
        indexes=[slice(None),*(lbl!=i for i in range(10))]
        all_terms=[final.previous.gaussian_scores({a:all_banks[a] for a in roles},ref,i) for i in indexes]
        gridmap={r:r+"_grid" for r in (base,center,mixed)}
        proof=dict(grid=dict(mapping=gridmap),archive="template")
        gridsha=save(self.grid/"confirmation.json",{})
        src={a:dict(path=plot.rel(self.grid/(a+".npz")),archive="h"+a,generation="grid_session") for a in ["reference",*roles[1:]]}
        physical_source=dict(path=plot.rel((self.ste if alias else self.root)/"candidate.npz"),archive="hp",generation="previous" if alias else "run")
        all_sources=dict(src,physical=physical_source)
        initial=dict(all_sources) if alias else dict(src)
        reused={a:[terms[a] for terms in all_terms] for a in roles if alias or a!="physical"}
        initial_banks={a:all_banks[a] for a in initial}
        run=save(self.root/"execution.json",dict(protocol=protocol,selection_sha256=selection,roles=roles,packed=weights,
            static_gains=static,manifest=h,scorer={},settings={},sources=proof,reused_banks=initial,
            new_arms=[] if alias else ["physical"],ordinary_deployment=True,gpu="NVIDIA GeForce RTX 5090"))
        physical_source["generation"]="previous" if alias else run
        clockroot=self.ste if alias else self.root
        times={a:1.3+i*.05 for i,a in enumerate(roles)}
        timing_arms={a:(fullname if a=="physical" and alias else a) for a in roles}
        tnames=list(timing_arms.values())
        session="previous" if alias else run
        clocksha=save(clockroot/"latency.json",dict(run=session,warmup=3,timed=10,order=final.grid.timing_order(rows,tnames),
            samples={b:[dict(id=r["id"],seed=r["seed"],seconds=times[a]) for r in rows[3:13]] for a,b in timing_arms.items()},
            median_seconds={b:times[a] for a,b in timing_arms.items()}))
        clock=dict(path=plot.rel(clockroot/"latency.json"),sha256=clocksha,run=session,arms=timing_arms,median_seconds=times,reused=alias)
        self.stack.enter_context(patch.object(final,"final_public",side_effect=lambda *args:
            (dict(initial_banks),dict(reused),dict(initial),clock if alias else None,proof)))
        self.stack.enter_context(patch.object(chart,"fresh_features",return_value=(all_banks["physical"],physical_source)
            if not alias else None))
        def oldpoint(protocol,name,quality,ah,csha,tsha,wh,role):
            import hashlib
            return dict(protocol=protocol,model="pixart",method=name,label=name,style="svd",count=5000,fid=quality,
                seconds=1.5,min_seconds=1.4,max_seconds=1.6,timing_sha256=tsha,score_sha256=csha,calls=10,steps=20,resolution=1024,
                ids_sha256=hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest(),quality_manifest_sha256=h,
                parameters_json=json.dumps(dict(features_sha256=ah,packed_sha256=wh,roles=[role])))
        baseline=[oldpoint(chart.GRID_PANEL,name,all_terms[0][role]["fid"],src[role]["archive"],gridsha,"grid_clock",
                           weights.get(role),role) for role,name in gridmap.items()]
        old_archives={b:("hp" if alias else "other") if r=="physical" else src[r]["archive"] for r,b in dict(physical=fullname,**{k:k for k in roles[1:]}).items()}
        old_archives["reference"]=src["reference"]["archive"]
        oldsha=save(self.ste/"confirmation.json",dict(roles=oldrows,feature_sha256=old_archives))
        baseline.extend(oldpoint(chart.STE_PANEL,name,all_terms[0]["physical" if role=="full" else role]["fid"],
            old_archives[name],oldsha,clocksha if alias else "other_clock",gate["weights_sha256"][fullname] if role=="full" else weights.get(role),role)
            for role,name in oldrows.items())
        context=dict(n=5000,run=run,selection_sha256=selection,protocol_sha256=protocol,roles=choice["roles"],winner=choice["winner"],
            gains=choice["gains"],packed_sha256=weights,sources=all_sources,feature_sha256={k:v["archive"] for k,v in all_sources.items()},
            timing=clock,median_seconds=times,new_images=0 if alias else 5000,reused_control_images=15000,
            reused_winner_images=5000 if alias else 0,labels=plan["labels_sha256"])
        result=dict(**context,**final.summary(all_banks,reused,lbl))
        def seal(r):
            hh=save(self.root/"confirmation.json",r)
            save(self.root/"completion.json",dict(status="measured",n=5000,run=run,protocol_sha256=protocol,selection_sha256=selection,
                confirmation_sha256=hh,latency_sha256=clocksha,new_images=context["new_images"]))
        seal(result)
        points=list(baseline)
        audit,paired,pending,rejected=self.collect(points)
        self.assertEqual((len(pending),len(rejected),audit["n"]),(0,0,5000))
        self.assertEqual(audit["identical_full_panel"],alias)
        self.assertEqual((len(points)-len(baseline),len(paired)),(0,0) if alias else (4,3))
        main=panel_rows(points,"pixart")
        if alias:
            self.assertTrue(all(r["protocol"]==chart.STE_PANEL for r in main))
            self.assertEqual(audit["timing"]["sha256"],clocksha)
        else:
            self.assertEqual(sum(r["protocol"]==chart.PANEL for r in main),4)
            self.assertEqual(main[-1]["label"],"Full STE (prior timing)")
            self.assertEqual(main[-1]["timing_sha256"],"other_clock")
            self.assertEqual({r["baseline"] for r in paired if r["primary"]},{base,center})
            with patch.object(plot.plt.Figure,"text",autospec=True,side_effect=plot.plt.Figure.text) as txt:
                plot.render([r for r in points if r["protocol"]==chart.PANEL],paired,self.scope)
            self.assertIn(chart.TITLE,[v.args[3] for v in txt.call_args_list])
        bad=dict(result,scores=dict(result["scores"],physical=dict(result["scores"]["physical"],fid=900.)))
        seal(bad)
        with self.assertRaisesRegex(ValueError,"Published endpoint-policy"):
            self.collect(list(baseline))
        seal(dict(result,feature_sha256=dict(result["feature_sha256"],reference="changed")))
        with self.assertRaisesRegex(ValueError,"candidate, timing or quantities"):
            self.collect(list(baseline))

    def test_novel_winner_retains_prior_full_only_with_verified_common_reference(self):
        self.exercise(alias=False)

    def test_exact_repeat_of_ste_final_is_one_panel(self):
        self.exercise(alias=True)


if __name__=="__main__":
    unittest.main()
