"""CPU checks for the frozen-pick policy comparison, missing coverage and inherited outcomes."""
from contextlib import ExitStack
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import category_gain_transfer as transfer

fit=transfer.fit


class TransferTests(unittest.TestCase):
    def test_original_iteration_order_breaks_weighted_fid_ties(self):
        all_points=[dict(gains=[1.,1.],balanced=3.),dict(gains=[1.2,1.],balanced=3.)]
        self.assertEqual(fit.choose(all_points,"balanced"),[1.,1.])

    def test_physical_alias_must_share_features_and_timing(self):
        g=[.9375,1.]
        frozen=dict(gains=dict(ordinary=g,balanced=list(g)),selected_verification_roles=dict(ordinary=["round1"],balanced=["round1"]))
        entry=dict(status="measured",gains=g,fid=13.,median_seconds=1.,feature_sha256="q",reference_sha256="r",timing_sha256="clock")
        result={"policies":{p:dict(entry) for p in frozen["gains"]}}
        transfer.verify_policy_results(frozen,result,2000)
        result["policies"]["balanced"]["timing_sha256"]="different"
        with self.assertRaisesRegex(ValueError,"inconsistent independent measurements"):
            transfer.verify_policy_results(frozen,result,2000)

    def test_future_receipt_waits_for_both_covered_policies_and_keeps_uncovered_gain_absent(self):
        with TemporaryDirectory(dir=fit.prior.ROOT) as tmp,ExitStack() as ctx:
            out=Path(tmp)
            ctx.enter_context(patch.object(fit,"OUT",out))
            g=[1.,1.0625]
            class_future=dict(current="pending")
            def model(m):
                return dict(gains={p:g for p in ("ordinary","balanced")},
                    scores=[dict(gains=g,ordinary=17.,balanced=18.)],
                    selected_verification_roles={p:([] if m=="sana" else ["v"]) for p in ("ordinary","balanced")})
            selected=dict(frozen_utc="frozen",models={m:model(m) for m in transfer.NAMES})
            fit.save(out/"selection.json",selected)
            ctx.enter_context(patch.object(fit,"selection",return_value=selected))
            def inspect(m,n,policies,registered):
                status="measured" if n==256 else "absent" if m=="sana" else class_future["current"]
                metrics=dict(fid=7.,median_seconds=1.,feature_sha256="file",reference_sha256="ref",timing_sha256="timing") if status=="measured" else {}
                return dict(status=status,policies={p:dict(gains=x,status=status,**metrics) for p,x in policies.items()})
            fake=SimpleNamespace(__file__=__file__,registered_arms=lambda m:({"v":g} if m=="flux" else {},[]),inspect=inspect)
            ctx.enter_context(patch.dict(sys.modules,category_gain_outcomes=fake))
            with self.assertRaisesRegex(FileNotFoundError,"Awaiting"):
                transfer.run(True)
            self.assertFalse((out/"verification2000.json").exists())
            self.assertFalse(fit.read(out/"report.json")["all_registered_2000_measured"])
            class_future["current"]="measured"
            transfer.run(True)
            first=fit.digest(out/"verification2000.json")
            transfer.run(True)
            self.assertEqual(fit.digest(out/"verification2000.json"),first)
            rep=fit.read(out/"verification2000.json")
            self.assertEqual((rep["n_new_images"],rep["panels"]["sana"]["status"],rep["panels"]["flux"]["status"]),(0,"absent","measured"))


if __name__=="__main__":
    unittest.main()
