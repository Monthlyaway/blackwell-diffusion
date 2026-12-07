from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import pixart_line_final5000 as f


class LineFinalTests(unittest.TestCase):
    def test_gate_identity_and_three_strict_quality_controls(self):
        identities={f.BASE:"b",f.CENTER:"c",f.line.PRIOR:"p","prior_fid40_endpoint":"p40"}
        scores={f.LINE:5.,f.BASE:6.,f.CENTER:7.,f.line.PRIOR:5.5}
        seconds={f.LINE:1.05,f.CENTER:1.}
        self.assertEqual(f.gate("new",identities,scores,seconds),("advanced",[]))
        for role,h in identities.items():
            self.assertEqual(f.gate(h,identities,scores,seconds),("inherited",[role]))
        for role in (f.BASE,f.CENTER,f.line.PRIOR):
            self.assertEqual(f.gate("new",identities,dict(scores,**{role:5.}),seconds)[0],"not_advanced")
        self.assertEqual(f.gate("new",identities,scores,dict(seconds,**{f.LINE:1.051}))[0],"not_advanced")
        with self.assertRaises(ValueError):
            f.gate("new",identities,scores,dict(seconds,**{f.LINE:float("nan")}))

    def test_conditional_difference(self):
        a=[{"fid":float(i)} for i in range(11)]
        b=[{"fid":v["fid"]+2} for v in a]
        d=f.contrast(a,b)
        self.assertEqual(d["delta"],-2.)
        self.assertEqual(d["approximate_t95"],[-2.,-2.])
        with self.assertRaises(ValueError):
            f.contrast(a[:3],b[:3])

    def test_alias_without_a_final_gpu_call(self):
        with patch.object(f,"compare_peer",side_effect=AssertionError("closed gate queried banks")):
            f.evaluate({}, {}, {}, [], {"advance":False})

    def session_case(self,same,additional,has_clock):
        n=20
        rows=[dict(id=str(i),category="synthetic") for i in range(n)]
        x=np.arange(n*3,dtype=float).reshape(n,3)/51
        ps={f.BASE:"base",f.CENTER:"half","physical":"line"}
        line_gain=[.5,.3125]
        other_gain=line_gain if same else [.4,.4]
        candidate_clock=dict(run="prior-session",path="prior-clock",sha256="clock-hash",
            arms={a:a for a in f.peer.ROLES},median_seconds={a:2.0 for a in f.peer.ROLES},reused=True) if has_clock else None
        banks={"reference":x,f.BASE:x+.2,f.CENTER:x+.1,f.MIXED:x+.5}
        scores={k:[{"fid":float(i+1)} for i in range(11)] for k in (f.BASE,f.CENTER,f.MIXED)}
        other=None
        if additional:
            other=dict(physical="line" if same else "other",gains=other_gain,source={"archive":"secondary"},scores=[{"fid":.3}]*11)
        sources={k:{"archive":"checksum_"+k} for k in banks}
        if has_clock:
            banks["physical"]=x+.3
            scores["physical"]=other["scores"] if same else [{"fid":.4}]*11
            sources["physical"]={"archive":"other-candidate"}
        plan=dict(final_manifest_sha256="manifest",references="real",scorer={},settings={},groups="groups")
        spec=dict(center=[.5,.5])
        with TemporaryDirectory(dir=f.ROOT/"artifacts") as temp,ExitStack() as s:
            out=Path(temp)
            d=dict(advance=True,gains=line_gain,packed=ps)
            s.enter_context(patch.object(f,"OUT",out))
            f.record(out/"protocol.json",plan)
            f.record(out/"selection.json",d)
            ctl=s.enter_context(patch.object(f,"compare_peer",return_value=(banks,scores,sources,candidate_clock,{},other)))
            s.enter_context(patch.object(f.line.parent,"packed_weights",side_effect=lambda pts:(
                {a:{} for a in pts},{a:a for a in pts},{a:"other" if a==f.OTHER else ps[a] for a in pts})))
            runtime=s.enter_context(patch.object(f.line.parent,"runtime"))
            if not has_clock or additional and not same:
                old_grid=out/"grid"
                old_full=out/"full"
                f.record(old_grid/"protocol.json",{})
                f.record(old_full/"protocol.json",dict(spec=dict(grid_implementation="implementation")))
                s.enter_context(patch.object(f.peer.grid,"OUT",old_grid))
                s.enter_context(patch.object(f.peer.full,"OUT",old_full))
                s.enter_context(patch.object(f.peer.grid,"bind",return_value="implementation"))
                s.enter_context(patch.object(f.peer.grid,"complete_references",return_value="real"))
                s.enter_context(patch.object(f.peer.grid,"Deployment",return_value=object()))
            fresh=s.enter_context(patch.object(f,"own_features",return_value=(x+.5,{"archive":"fresh"})))
            def benchmark(root,deploy,r,arms,run):
                f.record(root/"latency.json",{"measured":arms})
                return {a:1. for a in arms}
            bench=s.enter_context(patch.object(f.peer.grid,"benchmark",side_effect=benchmark))
            f.evaluate(plan,spec,{},rows,d)
            result=f.read(out/"confirmation.json")
            self.assertEqual(result["new_images"],0 if has_clock else n)
            self.assertEqual(fresh.call_count,0 if has_clock else 1)
            self.assertEqual(bench.call_count,0 if has_clock and (same or not additional) else 1)
            if same:
                self.assertEqual(result["contrasts"]["physical_minus_"+f.OTHER]["delta"],0)
            if additional:
                self.assertIn(f.OTHER,result["timing"]["median_seconds"])
            self.assertEqual(result["timing"]["reused"],has_clock and (same or not additional))
            if has_clock and same:
                runtime.assert_not_called()
            ctl.assert_called_once()

    def test_identical_peer_reuses_quality_and_latency(self):
        self.session_case(True,True,True)

    def test_unique_candidate_only_one_new_arm_and_same_stream_controls(self):
        self.session_case(False,True,False)

    def test_reused_full_ste_and_different_physical_peer_recotimed(self):
        self.session_case(False,True,True)


if __name__=="__main__":
    unittest.main()
