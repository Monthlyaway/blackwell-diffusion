"""CPU checks of SANA final promotion, Gaussian FID, paired uncertainty and receipt handling."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
from scipy.stats import t

import sana_masked_kv_final5000 as final
from search_fid_features import fid_terms


class FinalTests(TestCase):
    def test_gate_rejects_ties_slow_arms_and_equal_physical_weights(self):
        self.assertTrue(final.gate(True,9.,10.,1.05,1.))
        for case in ((True,10.,10.,1.,1.),(False,9.,10.,1.,1.),(True,9.,10.,1.0500001,1.)):
            self.assertFalse(final.gate(*case))
        for x in (float("nan"),0.,-1.):
            with self.assertRaises(ValueError):
                final.gate(True,9.,10.,x,1.)

    def test_exact_gaussian_fids_and_paired_jackknife_match_sample_space(self):
        rng = np.random.default_rng(42)
        real = rng.normal(size=(40,6)) @ rng.normal(size=(6,6))
        base = 1.3*real + rng.normal(size=real.shape)
        candidate = base + .25*rng.normal(size=real.shape)
        labels = np.tile(np.arange(10),4)
        banks = {"unit":base,"kv":candidate}
        summary = final.estimates(banks, real, labels, dict(baseline="unit",selected="kv"))
        differences = []
        for i,keep in enumerate([slice(None),*(labels!=g for g in range(10))]):
            expected = {k:fid_terms(b[keep],real[keep]) for k,b in banks.items()}
            actual = summary["scores"] if i==0 else summary["deleted_scores"][i-1]
            for k in expected:
                for term in ("fid","mean_squared_distance","covariance_distance"):
                    self.assertAlmostEqual(actual[k][term], expected[k][term], places=9)
            differences.append(expected["kv"]["fid"]-expected["unit"]["fid"])
        c=summary["contrasts"]["selected_minus_baseline"]
        d=np.asarray(differences[1:])
        se=np.sqrt(9./10*np.square(d-d.mean()).sum())
        np.testing.assert_allclose(c["delete_group_deltas"], d, atol=1e-9)
        self.assertAlmostEqual(c["se"],se,places=9)
        np.testing.assert_allclose(c["approximate_t95"],differences[0]+np.array([-1,1])*t.ppf(.975,9)*se,atol=1e-9)

    def test_score_orientation_and_group_validation(self):
        rng = np.random.default_rng(8)
        x = rng.normal(size=(30,5))
        b = x + 2.
        labels = np.arange(30)%10
        arms = dict(baseline="b",selected="x")
        out=final.estimates({"x":x,"b":b},x,labels,arms)
        self.assertAlmostEqual(out["contrasts"]["selected_minus_baseline"]["delta"],-20., places=10)
        for bad_labels in (labels[:-1],np.zeros_like(labels),np.where(labels==9,10,labels)):
            with self.assertRaises(ValueError):
                final.estimates({"x":x,"b":b},x,bad_labels,arms)
        with self.assertRaises(ValueError):
            final.estimates({"x":x,"b":b[:12]},x,labels,arms)

    def test_closed_gate_records_zero_final_images_without_gpu(self):
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            folder=Path(tmp)
            stack.enter_context(patch.object(final,"OUT",folder))
            for name,value in (("register",([],{})),("bind",([],[],None,{})),("freeze",dict(advance=False))):
                stack.enter_context(patch.object(final,name,return_value=value))
            measured=stack.enter_context(patch.object(final,"measure"))
            final.record(folder/"protocol.json",{})
            final.run("run")
            measured.assert_not_called()
            self.assertEqual(final.read(folder/"completion.json")["n"],0)
            self.assertEqual(final.read(folder/"completion.json")["status"],"not_advanced")
            (folder/"ordinary").mkdir()
            with self.assertRaisesRegex(ValueError,"conflict"):
                final.run("verify")

    def test_replay_parent_search_and_confirmation_before_freezing(self):
        study=final.study
        rng=np.random.default_rng(11)
        train_real=rng.normal(size=(128,4)); held_real=rng.normal(size=(400,4))
        search=[dict(id=str(i)) for i in range(128)]
        confirm=[dict(id=str(i),seed=i,category=str(i%10)) for i in range(400)]
        unit=study.label(study.BASE); full=study.label(study.FULL)
        identities={study.label(p):"physical-"+study.label(p) for p in study.GRID}
        outputs={}
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            root=Path(tmp)
            out=root/"final"
            stack.enter_context(patch.object(final,"PARENT",root))
            stack.enter_context(patch.object(final,"OUT",out))
            stack.enter_context(patch.object(final,"embedding_hash",return_value="embeddings"))
            # Generate the upstream selection with the real FID predictor and selector.
            def fake_panel(folder,rows,arms,impl,binding,deployment):
                ref=train_real if folder.name!="confirm400" else held_real
                banks={"reference":ref}
                for a in arms:
                    k,v=arms[a]
                    banks[a]=ref+(2-k-v)
                report=dict(run=folder.name,n=len(rows),feature_sha256="features",ordered_receipts_sha256="images",
                            order_sha256="order",scores={a:fid_terms(banks[a],ref) for a in arms})
                outputs[folder.name]=(banks,report)
                return banks,report
            impl=dict(physical_sha256=identities,reference_hashes=dict(search="ref1",confirm="ref2"))
            final.record(root/"fid_implementation.json",impl)
            final.record(out/"implementation.json",{})
            gpu="NVIDIA GeForce RTX 5090"
            final.record(root/"probes128/execution.json",dict(gpu=gpu))
            binding=dict(implementation_sha256=final.digest(root/"fid_implementation.json"),gpu=gpu,
                         embeddings_sha256="embeddings",references_sha256="ref1")
            with patch.object(study,"panel",side_effect=fake_panel):
                selection=study.search_fid(root,search,impl,binding,None)
            self.assertEqual(selection["winner"],full)
            arms=[unit,full]
            banks,report=fake_panel(root/"confirm400",confirm,dict(zip(arms,(study.BASE,study.FULL))),impl,binding,None)
            times={unit:1.,full:1.01}
            timing=dict(run="confirm400",warmup=3,timed=10,order=final.timing_order(confirm,arms),
                        samples={a:[dict(id=r["id"],seed=r["seed"],seconds=times[a]) for r in confirm[3:13]] for a in arms},
                        median_seconds=times)
            final.record(root/"confirm400/latency.json",timing)
            sha=final.digest(root/"selection.json")
            result=dict(**report,complete=True,roles=dict(baseline=unit,selected=full),gains=[1,1],advance=True,
                        selection_sha256=sha,latency_sha256=final.digest(root/"confirm400/latency.json"),
                        median_seconds=times,latency_ratio=1.01,group_assignments_sha256=study.objhash(study.groups(confirm).tolist()),
                        candidate_minus_base=dict(full=dict(delta=dict(fid=report["scores"][full]["fid"]-report["scores"][unit]["fid"]))))
            final.record(root/"confirmation.json",result)
            final.record(root/"completion.json",dict(status="measured",n=400,advance=True,
                selection_sha256=result["selection_sha256"],confirmation_sha256=final.digest(root/"confirmation.json"),
                latency_sha256=result["latency_sha256"]))
            stack.enter_context(patch.object(final,"replay_parent_panel",side_effect=lambda stage,*args: outputs[stage]))
            decision=final.freeze(search,confirm,impl)
            self.assertTrue(decision["advance"])
            self.assertEqual(set(decision["packed_sha256"]),set(arms))
            result["gains"]=[0,1]
            final.record(root/"confirmation.json",result)
            with self.assertRaisesRegex(ValueError,"FID400 promotion"):
                final.freeze(search,confirm,impl)

    def test_reject_changed_parent_image_evidence(self):
        report=dict(scores={"a":{"fid":7.0}},feature_sha256="sha",run="x")
        self.assertTrue(final.same_report(report,dict(report,scores={"a":{"fid":7.000000001}})))
        for other in (dict(report,feature_sha256="other"), dict(report,scores={"a":{"fid":7.001}}),
                      dict(report,scores={"b":{"fid":7.0}})):
            self.assertFalse(final.same_report(report,other))


if __name__ == "__main__":
    main()
