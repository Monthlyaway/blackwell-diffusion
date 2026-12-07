"""CPU policy and receipt checks for continuing the measured native FID40 line."""
from contextlib import ExitStack, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import pixart_physical_line_search as line


class LinePolicyTests(unittest.TestCase):
    def simulate(self, values, start=(.5,.375), initial=8., center=(.5,.5), origin=10.):
        supplied=iter(values)
        positions=[]
        def evaluate(point,index,kind):
            self.assertEqual(index,len(positions))
            positions.append(tuple(point))
            return next(supplied)
        point,score,steps,reason=line.walk(center,start,origin,initial,evaluate)
        return point,score,steps,reason,positions

    def test_realized_start_and_tie_stop(self):
        point,score,steps,_,visited=self.simulate([8.,7.5])
        self.assertEqual(visited,[(.5,.25),(.5,.3125)])
        self.assertEqual([x["accepted"] for x in steps],[False,True])
        self.assertEqual((point,score),([.5,.3125],7.5))

    def test_boundary_midpoint_and_limit(self):
        point,score,steps,reason,visited=self.simulate([7.,6.,5.,4.5])
        self.assertEqual(visited,[(.5,.25),(.5,.125),(.5,0.),(.5,.0625)])
        self.assertEqual(reason,"boundary_midpoint measured")
        self.assertEqual((point,score),([.5,.0625],4.5))
        self.assertEqual(len(steps),4)
        point,score,steps,reason,visited=self.simulate([7.,6.,5.,4.],center=(.125,.5),start=(.25,.5))
        self.assertEqual(reason,"four-proposal limit")
        self.assertEqual(visited,[(.375,.5),(.5,.5),(.625,.5),(.75,.5)])
        self.assertTrue(all(line.gain_name(v) in line.reachable((.125,.5),(.25,.5)) for v in visited))

    def test_no_signal_and_no_late_acceptance(self):
        self.assertEqual(self.simulate([],initial=10.)[:3],([.5,.5],10.,[]))
        p,s,steps,_,_=self.simulate([7.,9.,7.])
        self.assertEqual((p,s),([.5,.25],7.))
        self.assertEqual([r["kind"] for r in steps],["continue","continue","rejection_midpoint"])

    def test_query_ties_and_borrowed_clock_coverage(self):
        scores={line.CENTER:{"fid":8},line.PRIOR:{"fid":7},line.LINE:{"fid":7},line.FD:{"fid":2}}
        self.assertEqual(line.search_winner(scores),line.PRIOR)
        scores[line.CENTER]["fid"]=7
        self.assertEqual(line.search_winner(scores),line.CENTER)
        self.assertIsNone(line.timing_from_prior({"physical":{"p":"H"}},{"c":"missing"}))
        with self.assertRaises(ValueError):
            self.simulate([np.nan])


class FitResumeTest(unittest.TestCase):
    """Use genuine frozen producer inputs, no GPU. Mock only rendering and feature extraction."""
    def test_real_source_two_stub_trials_resume_and_tamper(self):
        spec=line.read(line.parent.OUT/"protocol.json")["spec"]
        rows=line.read(line.parent.OUT/"fit.json")
        proto=line.OUT/"protocol.json"
        with np.load(line.parent.OUT/"fit_center_features.npz",allow_pickle=False) as archive:
            center=archive["features"].copy()
        fake_scorer=SimpleNamespace(fid_features=lambda paths:center)
        class Deploy:
            calls=0
            def __init__(self,weights,mixed):
                self.weights=weights
                self.native=SimpleNamespace(transformer=object())
            def activate(self,arm):
                assert arm in self.weights
            def image(self,arm,row):
                Deploy.calls+=1
                return Image.new("RGB",(1024,1024))
        with TemporaryDirectory(dir=line.parent.ROOT/"artifacts") as tmp,ExitStack() as s:
            out=Path(tmp)
            (out/"protocol.json").write_bytes(proto.read_bytes())
            s.enter_context(patch.object(line,"OUT",out))
            runtime=s.enter_context(patch.object(line.parent,"runtime"))
            s.enter_context(patch.object(line.grid,"Deployment",Deploy))
            s.enter_context(patch.object(line.parent,"ImageEvaluator",return_value=fake_scorer))
            s.enter_context(patch.object(line.parent,"FixedPixArtDown",return_value=SimpleNamespace(enabled=nullcontext)))
            s.enter_context(patch.object(line.grid,"score_precision",nullcontext))
            line.fit(spec,rows,"test-impl")
            completion=line.read(out/"fit.json")
            self.assertEqual(completion["winner"],"v_minus")
            self.assertEqual(completion["new_images"],80)
            self.assertEqual(Deploy.calls,80)
            self.assertEqual(completion["stop_reason"],"rejection_midpoint measured")
            runtime.assert_called_once()
            before=line.digest(out/"fit.json")
            line.fit(spec,rows,"test-impl")
            self.assertEqual(line.digest(out/"fit.json"),before)
            runtime.assert_called_once()
            self.assertEqual(Deploy.calls,80)
            line.validated_fit("test-impl")
            image=next((out/"fit/trial_00/images").rglob("*.png"))
            image.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"Physical image changed"):
                line.fit(spec,rows,"test-impl")


class ReusedDeploymentTest(unittest.TestCase):
    def test_search_and_confirm_reuse_known_physical_checkpoint_without_gpu(self):
        points={line.CENTER:[.5,.5],line.PRIOR:[.5,.375],line.LINE:[.5,.375],line.FD:[.5,.5]}
        names={tuple(points[line.CENTER]):"center",tuple(points[line.PRIOR]):"prior",(0.,0.):"base"}
        matrix=np.arange(60,dtype=float).reshape(20,3)/60
        rows=[dict(category="test",id=str(i)) for i in range(20)]
        spec={"center":points[line.CENTER],"scorer":{},"panels":{k:{"manifest":k} for k in ("search","confirm")}}
        fit={"gains":points[line.PRIOR],"physical":"prior"}
        def packed(p):
            return {},{}, {k:names[tuple(v)] for k,v in p.items()}
        with TemporaryDirectory(dir=line.parent.ROOT/"artifacts") as tmp,ExitStack() as stack:
            out=Path(tmp)
            line.record(out/"fit.json",fit)
            clk=out/"latency.json"
            line.record(clk,{"fixture":"CPU unit test, no deployment"})
            prior=dict(physical={line.poll.POLL:"prior",line.CENTER:"center",line.FD:"center"},
                points={line.poll.POLL:points[line.PRIOR]},timing=dict(session="fixture",path=str(clk.relative_to(line.parent.ROOT)),
                sha256=line.digest(clk),arm={line.poll.POLL:"p",line.CENTER:"c",line.FD:"c"},
                seconds={line.poll.POLL:1.0,line.CENTER:2.0,line.FD:2.0}))
            def peers(stage,*args):
                catalog={"center":(matrix+1,out,stage+"c","checksum_c"),"prior":(matrix,out,stage+"p","checksum_p")}
                return catalog,matrix,"ref",{line.FD:points[line.FD]},{"prior_poll":"peer"},prior
            stack.enter_context(patch.object(line,"OUT",out))
            stack.enter_context(patch.object(line,"validated_fit",return_value=fit))
            stack.enter_context(patch.object(line,"add_prior_banks",side_effect=peers))
            stack.enter_context(patch.object(line,"embedding_receipt",return_value="embeddings"))
            stack.enter_context(patch.object(line.parent,"packed_weights",side_effect=packed))
            runtime=stack.enter_context(patch.object(line.parent,"runtime"))
            stack.enter_context(patch.object(line,"groups",return_value=np.arange(20)%10))
            line.evaluate("search",spec,rows,"implementation")
            selected=line.read(out/"search/selection.json")
            self.assertEqual(selected["winner"],line.PRIOR)
            self.assertEqual(selected["new_images"],0)
            line.evaluate("confirm",spec,rows,"implementation")
            result=line.read(out/"confirm/completion.json")
            self.assertEqual(result["selected_physical"],"prior")
            self.assertEqual(result["timing"]["seconds"][line.LINE],1.)
            self.assertEqual(result["timing"]["new_timed_calls"],0)
            self.assertEqual(result["new_images"],0)
            runtime.assert_not_called()


if __name__=="__main__":
    unittest.main()
