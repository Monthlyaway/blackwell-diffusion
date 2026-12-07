"""CPU tests of promotion, frozen physical bank reuse, canonical scoring and co-timing."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import pixart_local_secant_evaluate as ev


class LocalEvaluationTests(unittest.TestCase):
    def test_gate_zero_tie_negative_and_malformed(self):
        def decision(local, physical, ste, expected):
            return ev.decide(dict(gradient=local, physical=physical, original_ste=ste, advance=expected))
        self.assertTrue(decision([1,0],[1,0],[0,0],True))
        self.assertTrue(decision([1,0],[1,0],[-1,0],True))
        self.assertFalse(decision([1,1],[1,0],[1,0],False))
        self.assertFalse(decision([1,1],[1,0],[1,1],False))
        self.assertFalse(decision([1,1],[0,0],[1,0],False))
        self.assertFalse(decision([0,0],[1,0],[1,0],False))
        self.assertFalse(decision([-1,1],[1,0],[-1,0],False))
        with self.assertRaises(ValueError):
            decision([1,0],[1,0],[-1,0],False)
        with self.assertRaises(ValueError):
            decision([np.nan,0],[1,0],[-1,0],False)

    def setUp(self):
        self.stack=ExitStack()
        self.addCleanup(self.stack.close)
        self.clean=TemporaryDirectory(dir=ev.parent.ROOT)
        self.addCleanup(self.clean.cleanup)
        self.root=Path(self.clean.name)
        self.local,self.full,self.fd=[self.root/x for x in ("local","full","fd")]
        for module,path in [(ev,self.local),(ev.fd,self.fd),(ev.parent,self.full)]:
            self.stack.enter_context(patch.object(module,"OUT",path))
        self.spec={"panels":{k:{"manifest":k} for k in ("search","confirm")}, "scorer":{}, "center":[.5,.5]}
        self.rows=[dict(id=str(i), category=str(i%10)) for i in range(100)]
        self.rng=np.random.default_rng(17)
        self.ref=self.rng.normal(size=(len(self.rows),4))
        self.fit=dict(gradient=[1.,0.],physical=[1.,0.],original_ste=[0.,1.],advance=True)
        self.write_fit()

    def write_fit(self):
        ev.record(self.local/"fit.json",self.fit)
        ev.record(self.fd/"fit/completion.json",{"fid_secant":{"components":self.fit["physical"]}})
        ev.record(self.full/"fit/completion.json",{"full_gradient":self.fit["original_ste"]})

    def test_gate_closed_both_stages_are_cpu_only(self):
        self.fit.update(gradient=[0.,1.],advance=False)
        self.write_fit()
        with patch.object(ev.parent,"runtime",side_effect=AssertionError("unexpected hardware access")):
            for stage,marker in (("search","selection"),("confirm","completion")):
                ev.evaluate(stage,self.spec,self.rows,"impl")
                receipt=ev.read(self.local/stage/(marker+".json"))
                self.assertEqual((receipt["n"],receipt["status"]),(0,"fit_gate_closed"))

    def weights(self, points):
        hashes={k:str(tuple(v)) for k,v in points.items()}
        seen={}
        aliases={k:seen.setdefault(h,k) for k,h in hashes.items()}
        return {k:{} for k in seen.values()}, aliases, hashes

    def test_physical_alias_across_all_methods_and_cotiming(self):
        points=ev.proposals(self.spec["center"],self.fit["gradient"])
        ctrls={ev.CENTER:points[ev.CENTER],"full":points["local_025"],"finite_difference":points["local_050"]}
        catalog={str(tuple(ctrls[a])):(self.ref+i,self.full/"search",a,a+"_sha") for a,i in
                 ((ev.CENTER,.4),("full",0),("finite_difference",.2))}
        runtime=self.stack.enter_context(patch.object(ev.parent,"runtime"))
        self.stack.enter_context(patch.object(ev.parent,"embeddings", return_value="emb"))
        self.stack.enter_context(patch.object(ev.parent,"packed_weights",side_effect=self.weights))
        self.stack.enter_context(patch.object(ev,"peer_banks",return_value=(catalog,self.ref,"ref",ctrls,{"p":"peer"})))
        measured=self.stack.enter_context(patch.object(ev.grid,"measure",side_effect=AssertionError("new images requested")))
        deploy=self.stack.enter_context(patch.object(ev.grid,"Deployment"))
        ev.evaluate("search",self.spec,self.rows,"impl")
        result=ev.read(self.local/"search/selection.json")
        self.assertEqual(result["winner"],"local_025")
        self.assertEqual(result["scores"]["local_025"],result["scores"]["full"])
        self.assertEqual(result["new_images"],0)
        deploy.assert_not_called()
        def clock(folder, deployment, rows, arms, run):
            self.assertEqual(arms,["local",ev.CENTER,"finite_difference"])
            ev.record(folder/"latency.json",{"run":run,"times":arms})
            return {a:i+1 for i,a in enumerate(arms)}
        with patch.object(ev.grid,"benchmark",side_effect=clock) as timing:
            ev.evaluate("confirm",self.spec,self.rows,"impl")
            self.assertEqual(timing.call_count,1)
        confirmed=ev.read(self.local/"confirm/completion.json")
        self.assertEqual(confirmed["seconds"]["full"],confirmed["seconds"]["local"])
        self.assertEqual(confirmed["contrasts"]["full"]["full"]["delta"]["fid"],0.)
        self.assertEqual(confirmed["new_images"],0)
        self.assertEqual(runtime.call_count,2)
        measured.assert_not_called()
        deploy.assert_called_once()

    def test_search_needs_new_unique_arm_and_scores_against_canonical_reference(self):
        points=ev.proposals(self.spec["center"],self.fit["gradient"])
        ctrls={ev.CENTER:points[ev.CENTER],"full":points[ev.CENTER],"finite_difference":points[ev.CENTER]}
        catalog={str(tuple(ctrls[ev.CENTER])):(self.ref,self.full/"search","grid","sha")}
        self.stack.enter_context(patch.object(ev.parent,"runtime"))
        self.stack.enter_context(patch.object(ev.parent,"embeddings", return_value="emb"))
        self.stack.enter_context(patch.object(ev.parent,"packed_weights",side_effect=self.weights))
        self.stack.enter_context(patch.object(ev,"peer_banks",return_value=(catalog,self.ref,"ref",ctrls,{})))
        self.stack.enter_context(patch.object(ev.grid,"Deployment"))
        self.stack.enter_context(patch.object(ev.parent,"FixedPixArtDown"))
        fresh={"local_025":self.ref+.4,"local_050":self.ref+.6,"reference":self.ref+20}
        with patch.object(ev.grid,"measure",return_value=(fresh,{"feature_sha256":{a:a for a in fresh}})) as measure:
            ev.evaluate("search",self.spec,self.rows,"impl")
            self.assertEqual(measure.call_args.args[2],["local_025","local_050"])
        result=ev.read(self.local/"search/selection.json")
        self.assertEqual(result["new_images"],len(self.rows)*2)
        self.assertEqual(result["winner"],ev.CENTER)
        self.assertAlmostEqual(result["scores"]["local_025"]["fid"],.4**2*4)
        with patch.object(ev.parent,"runtime",side_effect=AssertionError("unexpected hardware access")):
            ev.evaluate("confirm",self.spec,self.rows,"impl")
        self.assertEqual(ev.read(self.local/"confirm/completion.json")["status"],"center_won_search")

    def test_fd_peer_reopens_feature_receipts_and_rejects_hash_change(self):
        points=ev.fd.candidate_points(self.spec["center"],self.fit["physical"])
        pf=self.full/"search/selection.json"
        ev.record(pf,dict(winners={"full":ev.CENTER},points={ev.CENTER:self.spec["center"]}))
        ev.record(pf.parent/"execution.json",{})
        ff=self.fd/"fit/completion.json"
        ev.record(self.fd/"fit/execution.json",{})
        ev.record(ff,dict(fid_secant={"components":self.fit["physical"]},points=points,
                          run=ev.digest(self.fd/"fit/execution.json")))
        ev.record(self.fd/"implementation.json",{})
        sf=self.fd/"search/selection.json"
        _,_,h=self.weights(points)
        available={h[ev.CENTER]:"parent_center"}
        labels=list(ev.fd.OPTIONS)
        mapping,needed=ev.fd.routing(labels,h,available)
        ex=sf.parent/"execution.json"
        ev.record(ex,dict(impl=ev.digest(self.fd/"implementation.json"),fit=ev.digest(ff), selection=None,
            manifest="search",embeddings="emb",physical=h,parent_result=ev.digest(pf),
            parent_execution=ev.digest(pf.parent/"execution.json"),mapping={k:list(v) for k,v in mapping.items()},
            generated=needed,fixed_down=True))
        checks={a:a+"sha" for a in ["parent_center",*needed,"reference"]}
        p_report={"feature_sha256":checks}
        existing={"reference":self.ref,"parent_center":self.ref+.3}
        fresh={a:self.ref+i for a,i in zip(needed,(.4,.5),strict=True)}
        scores={}
        sources={}
        for key,(dataset,a) in mapping.items():
            matrix=(fresh if dataset=="new" else existing)[a]
            folder=(sf if dataset=="new" else pf).parent
            scores[key]=ev.fid_terms(matrix,self.ref)
            sources[key]=dict(dataset=dataset,arm=a,physical=h[key],feature_sha256=checks[a],
                              relative_features=str((folder/"features"/(a+".npz")).relative_to(ev.parent.ROOT)))
        result=dict(fit=ev.digest(ff),points=points,winner=ev.fd.winner(scores),scores=scores,sources=sources,
            parent_result=ev.digest(pf),run=ev.digest(ex),n=len(self.rows),physical=h,
            reference_sha256=checks["reference"],new_images=len(needed)*len(self.rows))
        ev.record(sf,result)
        with (patch.object(ev.fd,"verified_peer",return_value=(existing,p_report,available,pf)),
              patch.object(ev.parent,"packed_weights",side_effect=self.weights),
              patch.object(ev.grid,"measure",return_value=(fresh,{"feature_sha256":checks})) as reopen):
            catalog,*_=ev.peer_banks("search",self.spec,self.rows,"emb")
            self.assertEqual(set(catalog),{h[a] for a in labels})
            self.assertIsNone(reopen.call_args.kwargs["deployment"])
            result["sources"][needed[0]]["feature_sha256"]="altered"
            ev.record(sf,result)
            with self.assertRaisesRegex(ValueError,"source or canonical FID"):
                ev.peer_banks("search",self.spec,self.rows,"emb")


if __name__=="__main__":
    unittest.main()
