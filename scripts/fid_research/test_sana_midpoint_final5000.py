"""Exercise the promotion boundary, separate-session donor reuse and observer-free two-arm clock."""
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import sana_midpoint_final5000 as final


def gate_fixture(first, second, effect, ratio):
    arms = final.midpoint.ARMS
    mean = {a:(x+y)/2 for a,x,y in zip(arms,first,second)}
    winner = min(arms,key=mean.__getitem__)
    challenger = min(arms[1:],key=mean.__getitem__)
    spec = dict(schedules=dict(stock=[1.]*20,fd=[1.]+[.5]*18+[1.],mse=[1.]+[.25]*18+[1.]),
                timesteps=list(range(20)),sigmas=list(range(21)),stock_transformer="release")
    selection = dict(fids={"search-a":dict(zip(arms,first)), "search-b":dict(zip(arms,second)), "mean":mean},
                     winner=winner,nonstock=challenger,winner_schedule=spec["schedules"][winner],
                     nonstock_schedule=spec["schedules"][challenger])
    roles = final.midpoint.roles_for("confirm",challenger)
    fids = {key:4. for key in roles}
    seconds = {key:1. for key in roles}
    fids["native_selected"] += effect
    seconds["native_selected"] = ratio
    conf = dict(winner=winner,nonstock=challenger,roles={k:list(v) for k,v in roles.items()},fids=fids,
                timing=dict(median_seconds=seconds),timing_ratio=dict(native=ratio),
                contrasts=dict(native_selected_minus_stock=dict(value=effect)),
                native_winner_minus_stock=dict(value=effect if winner != "stock" else 0.))
    return spec, selection, conf


class MidpointFinal(unittest.TestCase):
    def test_only_global_search_winner_can_advance(self):
        values = final.decision_values(*gate_fixture([1.,1.,2.],[1.,1.,2.],-.2,.9))
        self.assertEqual((values["promote"],values["new_final_images"],values["selected"]), (False,0,"stock"))
        self.assertEqual(values["native_winner_minus_stock400"],0.)
        for effect,ratio,advance in [(-.2,1.05,True),(-.2,1.050001,False),(0.,.5,False)]:
            spec,sel,conf = gate_fixture([3.,2.,1.],[3.,1.,2.],effect,ratio)
            with self.subTest(effect=effect,ratio=ratio):
                out = final.decision_values(spec,sel,conf)
                self.assertEqual((out["promote"],out["selected"],out["new_final_images"]),(advance,"fd",5000 if advance else 0))
        sel["fids"]["mean"]["fd"] += 1
        with self.assertRaisesRegex(ValueError,"Global winner"):
            final.decision_values(spec,sel,conf)

    def test_closed_branch_seals_zero_cost_without_donor(self):
        with TemporaryDirectory() as tmp, ExitStack() as contexts:
            root = Path(tmp)
            out = root/"final"
            choice = dict(promote=False,selected="stock")
            final.freeze(out/"decision.json", choice)
            for name,val in (("OUT",out),("ROOT",root)):
                contexts.enter_context(patch.object(final,name,val))
            contexts.enter_context(patch.object(final,"prepare",return_value=([],{},{})))
            contexts.enter_context(patch.object(final,"gate",return_value=choice))
            donor = contexts.enter_context(patch.object(final.final.archived,"released"))
            for stage in ("gate","run","verify"):
                final.execute(stage)
            donor.assert_not_called()
            self.assertEqual(final.read(out/"completion.json")["new_timed_calls"],0)
            self.assertTrue((out/"verified.sha256").is_file())
            self.assertFalse((out/"execution.json").exists())

    def test_eligible_run_uses_one_new_feature_bank_and_two_observer_free_timing_arms(self):
        spec, sel, conf = gate_fixture([3.,1.,2.],[3.,1.,2.],-.2,1.)
        choice = final.decision_values(spec,sel,conf)
        rows = [dict(id=str(i),seed=i) for i in range(5000)]
        rng=np.random.default_rng(608)
        real = rng.normal(size=(5000,4)).astype(np.float32)
        shift = np.eye(4,dtype=np.float32)[0]
        stock, new = real+shift, real+.5*shift
        labels=np.tile(np.arange(10),500)
        scores=final.final.gaussian_scores({"stock":stock,"fd":new},real,slice(None))
        donor=dict(embeddings_sha256="text", stock_completion_sha256="stock5000", run="prior",score=scores["stock"])
        plan=dict(group_assignments_sha256=final.objhash(labels.tolist()),scorer={})
        new_banks={"reference":real.copy(),"fd":new}
        measured, timed = [], []
        class Model:
            observing=True
            @contextmanager
            def timing(self):
                self.observing=False
                try:
                    yield self
                finally:
                    self.observing=True

            def restore(self):
                self.restored=True

        model=Model()

        def quality(folder, actual, arms, run, policy, deployment):
            self.assertEqual((len(actual),arms),(5000,["fd"]))
            measured.append(deployment)
            return new_banks,dict(scores={"fd":scores["fd"]})

        def clock(folder, live, actual, arms, run):
            self.assertEqual(arms,["stock","fd"])
            if live is not None:
                self.assertFalse(live.observing)
                timed.append(live)
                samples={a:[dict(id=r["id"],seed=r["seed"],seconds=1.) for r in actual[3:13]] for a in arms}
                final.freeze(folder/"latency.json",dict(run=run,warmup=3,timed=10,order=final.final.timing_order(actual,arms),
                                                       samples=samples,median_seconds={a:1. for a in arms}))
            return final.read(folder/"latency.json")["median_seconds"]

        with TemporaryDirectory() as tmp, ExitStack() as c:
            out=Path(tmp)/"final"
            c.enter_context(patch.object(final,"OUT",out))
            final.freeze(out/"decision.json",choice)
            final.freeze(out/"protocol.json",plan)
            for ns,name,val in ((final.midpoint,"register",({},spec)), (final.final.archived,"released",(stock,real,donor)),
                                (final.midpoint.head.panels,"embeddings","text"), (final.midpoint,"prepare_device",None),
                                (final.midpoint.solver,"Deployment",model), (final.midpoint,"QualityCalls",model),
                                (final.midpoint,"audit_calls",dict(n=5000)),(final.midpoint.study,"groups",labels)):
                c.enter_context(patch.object(ns,name,return_value=val))
            c.enter_context(patch.object(final.midpoint.study,"measure",side_effect=quality))
            c.enter_context(patch.object(final.midpoint.study,"benchmark",side_effect=clock))
            final.measure("run",rows,spec,plan,choice)
            final.measure("verify",rows,spec,plan,choice)
            self.assertEqual((measured,timed),([model,None],[model]))
            result=final.read(out/"confirmation.json")
            self.assertEqual((result["new_quality_images"],result["reused_stock_images"]),(5000,5000))
            delta=result["statistics"]["contrasts"]["selected_minus_baseline"]
            self.assertAlmostEqual(delta["delta"],-.75,places=6)
            np.testing.assert_allclose(delta["delete_group_deltas"],[-.75]*10,atol=1e-6)
            old=final.read(out/"latency.json")
            old["samples"]["fd"][0]["id"]="replaced"
            import json
            (out/"latency.json").write_text(json.dumps(old))
            with self.assertRaisesRegex(ValueError,"timing prompts"):
                final.measure("verify",rows,spec,plan,choice)
            new_banks["reference"]+=.1
            with self.assertRaisesRegex(ValueError,"Different reference"):
                final.measure("verify",rows,spec,plan,choice)


if __name__ == "__main__":
    unittest.main()
