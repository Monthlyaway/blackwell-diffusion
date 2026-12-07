"""Check that pooled coordinate confirmation uses the actual anchor and ordinary controls."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import pixart_pooled_coordinate_confirm as panel


class CoordinateConfirmation(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory(dir=panel.parent.ROOT/"artifacts")))
        self.out = self.root / "coordinate"
        self.patch = lambda obj,key,**kw: stack.enter_context(patch.object(obj,key,**kw))
        self.patch(panel,"OUT",new=self.out)
        self.patch(panel.parent,"OUT",new=self.root/"parent")
        self.patch(panel.fd,"OUT",new=self.root/"fd")
        panel.record(self.out/"fit.json", {"fixture":"coordinate"})
        panel.record(self.out/"design.json", {"fixture":"design"})
        self.anchor = [.5,.375]
        self.hashes = {k:"physical-"+k for k in [panel.BASE,panel.CENTER,panel.SECANT,panel.ANCHOR,panel.CANDIDATE]}
        panel.record(self.root/"trajectory_pooled_fid_v1/selection.json",
                     dict(gains=self.anchor, fid=150., selected_physical=self.hashes[panel.ANCHOR]))
        panel.record(panel.fd.OUT/"search/selection.json",
                     dict(winner="secant_0",points={"secant_0":[.29,.25]},
                          scores={panel.CENTER:{"fid":3.},"secant_0":{"fid":1.},"secant_1":{"fid":2.}}))
        self.trained = dict(gains=[.375,.375], anchor_physical=self.hashes[panel.ANCHOR], fid=149.,
                            advance=True, selected_physical=self.hashes[panel.CANDIDATE])
        self.spec = dict(center=[.5,.5],panels={"confirm":{"manifest":"fixture"}},scorer={})
        self.rows = [dict(id=str(i),category=str(i%10)) for i in range(100)]
        self.real = np.arange(100,dtype=np.float32)[:,None]
        self.controls = {h:(self.real+1,self.root,k,"feature-"+k) for k,h in self.hashes.items() if k!=panel.CANDIDATE}
        self.runtime = self.patch(panel.parent,"runtime")
        self.patch(panel.parent,"packed_weights",return_value=({k:{} for k in self.hashes},{k:k for k in self.hashes},self.hashes))
        self.patch(panel.line,"embedding_receipt",return_value="emb")
        prior = {"physical":{panel.poll.POLL:self.hashes[panel.ANCHOR],panel.poll.EXTRAPOLATED:self.hashes[panel.SECANT]}}
        self.patch(panel.line,"add_prior_banks",side_effect=lambda *args:(self.controls.copy(),self.real,"ref",{},{} ,prior))
        self.patch(panel.line,"timing_from_prior",return_value=None)
        self.patch(panel.grid,"Deployment")
        fresh = {panel.CANDIDATE:self.real.copy(),"reference":self.real.copy()}
        self.measure = self.patch(panel.grid,"measure",return_value=(fresh,{"feature_sha256":{panel.CANDIDATE:"new"}}))
        def clock(folder, deploy, rows, arms, run):
            panel.record(folder/"latency.json",{"run":run,"arms":arms},immutable=True)
            return {a:1.3 for a in arms}
        self.patch(panel.grid,"benchmark",side_effect=clock)

    def run_confirmation(self):
        panel.confirm(self.spec,self.rows,self.trained)
        return panel.line.read(self.out/"confirm/completion.json")

    def test_frozen_anchor_closes_without_gpu(self):
        self.trained.update(gains=self.anchor,fid=150.,advance=False,selected_physical=self.hashes[panel.ANCHOR])
        result=self.run_confirmation()
        self.assertEqual((result["status"],result["n"],result["new_images"]),("not_advanced",0,0))
        self.runtime.assert_not_called()

    def test_missing_control_cannot_be_substituted(self):
        del self.controls[self.hashes[panel.SECANT]]
        with self.assertRaisesRegex(ValueError,"ordinary control bank"):
            self.run_confirmation()
        self.runtime.assert_not_called()

    def test_new_candidate_shared_controls_and_cpu_replay(self):
        result=self.run_confirmation()
        self.assertEqual(result["new_images"],len(self.rows))
        self.assertEqual(result["timing"]["new_timed_calls"],50)
        self.assertEqual(result["contrasts"][panel.ANCHOR]["full"]["delta"]["fid"],-1.)
        self.assertEqual(result,self.run_confirmation())
        self.runtime.assert_called_once()
        self.assertIsNone(self.measure.call_args.args[-1])


if __name__=="__main__":
    unittest.main()
