"""CPU coverage, physical aliases, paired FID and plot provenance for the SANA scope controls."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
from scipy.stats import t

import plot_fid_latency as plot
import plot_sana_scope400 as chart
import sana_scope400 as scope


class ScopeTests(TestCase):
    def test_live_protocol_uses_real_sana_metadata_masks_and_matched_design(self):
        rows,spec=scope.register()
        meta=scope.read(scope.study.CONFIG.with_name("layer_metadata.json"))
        self.assertEqual(len(rows),400)
        self.assertEqual(spec["protected_layers"],sorted(n for n in meta if scope.protected_text_kv(n)))
        self.assertEqual(len(spec["protected_layers"]),40)
        for arm in scope.ROLES:
            summary=scope.cover(arm,meta)
            self.assertEqual((summary["native"],summary["bf16"]),(scope.NATIVE[arm],200-scope.NATIVE[arm]))
        self.assertEqual(spec["scorer"],scope.study.policy())

    def test_dedup_and_ownership_if_centered_selects_parent_or_baseline(self):
        spec=scope.read(scope.OUT/"protocol.json")
        impl=scope.read(scope.PARENT/"fid_implementation.json")
        for b,m,w,role,n in (("b","b","b","parent",3),("b","m","m","parent",4),("b","m","w","centered_half",5)):
            labels={"baseline":b,"parent":m,role:w}
            locked=dict(roles=labels,selected=role,parent_gains=[0.,.5],gains=[.5,.5],centered_fid128_sha256="s2",
                        parent_fid128_sha256="s1",parent_fid400_sha256="c1",centered_confirmation_sha256="c2")
            sel=scope.select_rows(locked,impl,spec)
            self.assertEqual(len(sel["arms"]),n)
            self.assertEqual(len(set(sel["physical"].values())),n)
            self.assertEqual(sel["physical"][sel["roles"][scope.CENTERED]],w)
            self.assertEqual(sel["owner"][scope.CENTERED],"parent" if role=="parent" else "centered")
            self.assertEqual(sel["arms"][:2],list(scope.NEW))

    def test_all_pairs_use_paired_jackknife_and_comparable_score_direction(self):
        rng=np.random.default_rng(83)
        real=rng.normal(size=(40,3))
        arms={a:real+(i+1)*.1+rng.normal(size=real.shape)*.05 for i,a in enumerate(scope.ROLES)}
        labels=np.arange(40)%10
        result=scope.statistics(arms,real,labels)
        self.assertEqual(len(result["contrasts"]),10)
        for key,v in result["contrasts"].items():
            native,baseline=v["candidate"],v["control"]
            direct=scope.study.paired_estimates(arms[native],arms[baseline],real,labels)
            self.assertAlmostEqual(v["delta"],direct["full"]["delta"]["fid"])
            np.testing.assert_allclose(v["approximate_t95"],direct["intervals"]["fid"]["approximate_t95"])
            self.assertEqual(key,native+"_minus_"+baseline)
        for bad in (np.zeros_like(labels),labels[:-1]):
            with self.assertRaises(ValueError):
                scope.statistics(arms,real,bad)

    def test_plot_verifies_before_publishing_and_keeps_one_row_per_physical(self):
        with TemporaryDirectory(dir=plot.ROOT/"artifacts") as temp, ExitStack() as stack:
            root=Path(temp)/"panel"; parent=Path(temp)/"upstream"
            stack.enter_context(patch.object(scope,"OUT",root))
            stack.enter_context(patch.object(scope,"PARENT",parent))
            pts,ii,pending=[],[],[]
            chart.collect(plot,pts,ii,pending)
            self.assertEqual(len(pending),1)
            rows=[dict(id=f"id{i}",seed=i,category=str(i%10)) for i in range(400)]
            scope.record(parent/"confirm400.json",rows)
            scope.record(root/"completion.json",{})
            arms=[scope.BF16,scope.MIXED,scope.BASE]
            roles=dict(zip(scope.ROLES,[*arms,scope.BASE,scope.BASE]))
            physical={a:"weights-"+a for a in arms}
            scope.record(root/"selection.json",dict(arms=arms,roles=roles,physical=physical,gains={scope.BASE:[0,0]}))
            med={a:1.+.05*i for i,a in enumerate(arms)}
            clock=dict(median_seconds=med,samples={a:[dict(id=r['id'],seed=r['seed'],seconds=med[a]) for r in rows[3:13]] for a in arms})
            scope.record(root/"latency.json",clock)
            fids={a:dict(fid=10.+i) for i,a in enumerate(arms)}
            source={}
            for a in arms:
                # SVD32 features come from the matched upstream confirmation.
                path=(parent if a==scope.BASE else root)/(a+".npz")
                np.savez(path,features=np.zeros((400,4)))
                source[a]=dict(feature=plot.rel(path),sha256=plot.digest(path))
            cov={a:{"native":scope.NATIVE[a],"total":200} for a in arms}
            datum=dict(coverage=cov,sources=source,scores=fids,group_assignments_sha256="groups",
                       speedup_vs_bf16={a:med[scope.BF16]/med[a] for a in arms},
                       contrasts=dict(baseline_minus_mixed=dict(candidate=scope.BASE,control=scope.MIXED,delta=1.,approximate_t95=[.8,1.2])))
            scope.record(root/"confirmation.json",datum)
            verify=stack.enter_context(patch.object(scope,"run",return_value=datum))
            chart.collect(plot,pts,ii,[])
            verify.assert_called_once_with("verify")
            self.assertEqual([r["native_projection_count"] for r in pts],[0,160,200])
            self.assertEqual([r["count"] for r in pts],[400]*3)
            self.assertEqual([r["timing_source"] for r in pts],[plot.rel(root/"latency.json")]*3)
            self.assertTrue(ii[0]["primary"])
            verify.side_effect=ValueError("changed native source")
            with self.assertRaises(ValueError):
                chart.collect(plot,[],[],[])


if __name__=="__main__":
    main()
