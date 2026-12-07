"""CPU regression tests for the shared PixArt ordinary 400-image comparison."""
import copy
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import pixart_joint_ordinary400 as joint
from pixart_last_step_fit import CONFIG


def timing_rows():
    return [
        dict(id=f"mjhq:row-{i:03}", filename=f"row-{i:03}", prompt=f"prompt {i}",
             seed=1000+i, category=f"category-{i%10}")
        for i in range(400)
    ]


def scalar_fid(candidate, reference):
    """Independent closed-form Gaussian FID for one real feature coordinate."""
    return float((candidate.mean()-reference.mean())**2
                 + (candidate.std(ddof=1)-reference.std(ddof=1))**2)


def fake_samples(rows, arms):
    def times(batch):
        return {
            arm: [
                dict(id=row["id"], seed=row["seed"], seconds=0.5+0.2*j+0.01*i)
                for i, row in enumerate(batch)
            ]
            for j, arm in enumerate(arms)
        }
    warmups = times(rows[:3])
    samples = times(rows[3:13])
    medians = {k:median(s["seconds"] for s in v) for k,v in samples.items()}
    return warmups, samples, medians


class JointOrdinary400(unittest.TestCase):
    def test_deduplicates_by_ordered_physical_identity_across_policy_roles(self):
        # Three policies hit exactly the same deployed matrices. BF16-protected K/V
        # is physically different even when its unprotected weights equal SVD32.
        physical = dict(svd32="svd-native", grid_center="center", full="full",
                        terminal="terminal", svd32_kv_bf16="svd-mixed",
                        fixed_reference="full", physical_fd="center", poll="full")
        roles = joint.representatives(physical)
        self.assertEqual(roles, dict(svd32="svd32", grid_center="grid_center", full="full",
                         terminal="terminal", svd32_kv_bf16="svd32_kv_bf16",
                         fixed_reference="full", physical_fd="grid_center", poll="full"))
        self.assertNotIn("bf16", roles)
        physical["fixed_reference"] = "new-physical"
        self.assertEqual(joint.representatives(physical)["fixed_reference"],"fixed_reference")

    def test_identical_policy_can_reuse_a_bank_only_with_its_actual_source_and_score(self):
        # Both selection criteria choose full_0, so all four roles can be scored
        # from three parent archives. Changing just one of the aliased references
        # must invalidate the aggregate, even when the other source still matches.
        rows = timing_rows()
        large, match = joint.choice.LARGE, joint.choice.MATCHED
        base, center = joint.BASE, joint.CENTER
        roles = {large:"full_0",match:"full_0",base:base,center:center}
        labels = {"full_0":"hash-full",base:"hash-base",center:"hash-center"}
        physical = {k:labels[v] for k,v in roles.items()}
        plan = dict(choices={"full":"full_0"}, manifest={"sha256":"manifest"}, embeddings="embeddings",
                    physical={"fixed_reference":labels["full_0"],"full":labels["full_0"],
                              base:labels[base],center:labels[center]})
        real = np.arange(len(rows),dtype=float)[:,None] / 100
        with TemporaryDirectory(dir=joint.ROOT) as directory:
            study = Path(directory)/"fixed-reference"
            parent = Path(directory)/"parent"
            shared = parent/"confirm"
            runfile = study/"confirm/execution.json"
            marker = study/"confirm/completion.json"
            joint.record(shared/"execution.json",{"stage":"confirm"})
            joint.record(study/"implementation.json",{"sources":{}})
            joint.record(study/"selection.json",{"winners":{large:"full_0",match:"full_0"}})
            catalog = {h:(real+i,shared,label,"archive-"+label) for i,(label,h) in enumerate(labels.items())}
            available = {h:v[2] for h,v in catalog.items()}
            spec = {"scorer":{"mode":"fixture"}}
            peers = {"parent":"parent-result"}
            common = dict(impl=joint.digest(study/"implementation.json"),manifest="manifest",
                          selection=joint.digest(study/"selection.json"),reference_sha256="canonical-real",
                          design=joint.choice.DESIGN,parent=peers["parent"],physical=physical,roles=roles)
            joint.record(runfile,dict(**common,mapping={k:["parent",a] for k,a in roles.items()},new_arms=[],
                               embeddings=plan["embeddings"],reduction="ordinary",scorer=spec["scorer"],
                               parent_execution=joint.digest(shared/"execution.json")))
            clock_arms = list(labels)
            _,samples,medians = fake_samples(rows,clock_arms)
            clock_run = joint.digest(shared/"execution.json")
            clock = shared/"latency.json"
            joint.record(clock,dict(warmup=3,timed=10,run=clock_run,samples=samples,
                                    median_seconds=medians,order=joint.grid.timing_order(rows,clock_arms)))
            timing = dict(path=str(clock.relative_to(joint.ROOT)),sha256=joint.digest(clock),session=clock_run,
                          arm=roles,seconds={k:medians[a] for k,a in roles.items()})
            sources = {}
            for k,a in roles.items():
                archive = shared/"features"/(a+".npz")
                sources[k] = dict(arm=a,sha256="archive-"+a,physical=physical[k],
                                  path=str(archive.relative_to(joint.ROOT)))
            published = dict(**common,n=len(rows),real_n=len(rows),new_images=0,stage="confirm",status="measured",
                             run=joint.digest(runfile),sources=sources,timing=timing,
                             scores={k:joint.fid_terms(catalog[h][0],real) for k,h in physical.items()})
            def check():
                joint.checked_extra(study,spec,rows,plan,real,catalog,available,
                                    "fixed_reference","canonical-real",peers)
            with patch.object(joint.parent,"OUT",parent), patch.object(
                    joint.grid,"measure",side_effect=AssertionError("Identical weights should reuse parent banks")):
                joint.record(marker,published)
                check()
                for field,value in (("sha256","archive-other"),("arm",center),("physical",labels[base])):
                    with self.subTest(changed_field=field):
                        corrupt=copy.deepcopy(published)
                        corrupt["sources"][large][field]=value
                        joint.record(marker,corrupt)
                        with self.assertRaisesRegex(ValueError,"archive"):
                            check()
                corrupt=copy.deepcopy(published)
                corrupt["scores"][match]["fid"] += .1
                joint.record(marker,corrupt)
                with self.assertRaisesRegex(ValueError,"FID"):
                    check()

    def test_fid_terms_and_paired_deletes_against_closed_form_scalar_gaussians(self):
        # Unequal row effects force paired deletion of the same real and fake IDs
        # to matter. One coordinate admits an independent closed form for each FID.
        labels = np.tile(np.arange(10), 4)
        i = np.arange(len(labels))
        real = (np.sin(i*.2) + labels*.03)[:, None]
        banks = {
            "svd32": 1.2*real + .2*np.cos(i*.1)[:,None] + .7,
            "grid_center": .9*real - .35,
            "full": real + .015*(labels**2)[:,None],
        }
        scores, pairs = joint.distributions(banks, real, labels)
        self.assertEqual(set(scores),set(banks))
        for name, x in banks.items():
            self.assertAlmostEqual(scores[name]["fid"],scalar_fid(x, real),places=10)
            self.assertAlmostEqual(scores[name]["fid"],scores[name]["mean_squared_distance"]
                                   +scores[name]["covariance_distance"],places=10)
            self.assertEqual(set(pairs[name]), {"svd32","grid_center"})
            for control in ("svd32","grid_center"):
                expected = scalar_fid(x, real) - scalar_fid(banks[control],real)
                drop = []
                for g in range(10):
                    keep = labels != g
                    drop.append(scalar_fid(x[keep],real[keep])
                                - scalar_fid(banks[control][keep],real[keep]))
                entry = pairs[name][control]
                self.assertAlmostEqual(entry["delta"],expected,places=10)
                np.testing.assert_allclose(entry["delete_group_deltas"],drop,atol=1e-10)
                se = np.sqrt(.9*np.sum((np.asarray(drop)-np.mean(drop))**2))
                self.assertAlmostEqual(entry["se"],se,places=10)
                # Student-t 97.5th percentile with nine degrees of freedom.
                np.testing.assert_allclose(entry["approximate_t95"],
                    [expected-2.262157162854099*se,expected+2.262157162854099*se],atol=1e-9)
        self.assertAlmostEqual(pairs["svd32"]["grid_center"]["delta"],
                               -pairs["grid_center"]["svd32"]["delta"])
        self.assertEqual(pairs["svd32"]["svd32"]["approximate_t95"],[0.,0.])

    @staticmethod
    def clock_fixture():
        rows = timing_rows()
        arms = ["svd32","grid_center","full","bf16"]
        warmups, samples, medians = fake_samples(rows, arms)
        raw = dict(run="session",warmup=3,timed=10,order=joint.grid.timing_order(rows,arms),
                   warmup_samples=warmups,samples=samples,median_seconds=medians)
        return rows,arms,raw

    def test_summary_uses_timed_samples_only_and_common_bf16_median(self):
        rows,arms,raw = self.clock_fixture()
        raw["warmup_samples"]["svd32"][0]["seconds"] = 1000.
        summary = joint.timing_summary(raw,arms,rows,"session")
        self.assertEqual(set(summary),set(arms))
        for arm in arms:
            secs = [s["seconds"] for s in raw["samples"][arm]]
            output = summary[arm]
            self.assertEqual(output["median_seconds"],median(secs))
            self.assertEqual((output["min_seconds"],output["max_seconds"]),(min(secs),max(secs)))
            self.assertAlmostEqual(output["bf16_speedup"],raw["median_seconds"]["bf16"]/median(secs))
        self.assertEqual(summary["bf16"]["bf16_speedup"],1.)

    def test_rejects_mismatched_joint_sessions_prompt_seed_and_clock_records(self):
        rows, arms, raw = self.clock_fixture()
        changes = [
            ("wrong timing nonce", lambda c:c.update(run="other")),
            ("wrong timed seed", lambda c:c["samples"]["full"][4].update(seed=-1)),
            ("wrong warmup id", lambda c:c["warmup_samples"]["full"][1].update(id="unmatched")),
            ("missing BF16 warmup", lambda c:c["warmup_samples"]["bf16"].pop()),
            ("warmup NaN", lambda c:c["warmup_samples"]["grid_center"][2].update(seconds=float("nan"))),
            ("zero elapsed time", lambda c:c["samples"]["full"][0].update(seconds=0.)),
            ("altered median", lambda c:c["median_seconds"].update(svd32=37.)),
            ("changed interleave", lambda c:c["order"][rows[4]["id"]].reverse()),
            ("missing timed arm", lambda c:c["samples"].pop("bf16")),
        ]
        for name, alter in changes:
            with self.subTest(name=name):
                corrupt = copy.deepcopy(raw)
                alter(corrupt)
                with self.assertRaises((ValueError,KeyError)):
                    joint.timing_summary(corrupt,arms,rows,"session")

    def test_layout_requires_all_full_bf16_and_exact_mixed_kv_set(self):
        expected = sorted(json.loads(CONFIG.with_name("layer_metadata.json").read_text()))
        protected = sorted(joint.grid.KV)
        native = sorted(set(expected)-set(protected))
        self.assertEqual((len(expected),len(native),len(protected)),(280,224,56))
        proof = dict(native=expected[:],mixed_native=native[:],mixed_bf16=protected[:],bf16=expected[:])
        joint.check_layout(proof,expected)
        for key in ("native","mixed_native","mixed_bf16","bf16"):
            with self.subTest(key=key):
                corrupt = copy.deepcopy(proof)
                corrupt[key][-1] = corrupt[key][0]
                with self.assertRaises(ValueError):
                    joint.check_layout(corrupt,expected)
        # Preserve the number of mixed native/protected layers but swap their identities.
        swapped = copy.deepcopy(proof)
        swapped["mixed_native"] = sorted([*native[1:],protected[0]])
        swapped["mixed_bf16"] = sorted([*protected[1:],native[0]])
        with self.assertRaises(ValueError):
            joint.check_layout(swapped,expected)


if __name__ == "__main__":
    unittest.main()
