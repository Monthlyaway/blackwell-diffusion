"""CPU checks for the physical pairs, prompt-clustered FID and archived ordinary confirmation."""
from collections import Counter
from contextlib import ExitStack, nullcontext
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import pixart_two_seed_fid as seed


class TwoSeed(unittest.TestCase):
    def rows(self):
        return [dict(id=f"p{i}",filename=f"p{i}",seed=i,prompt=f"caption {i}",category=f"c{i%10}") for i in range(40)]

    def test_registered_seeds_and_prompt_clusters_are_stable(self):
        rows=self.rows()
        seeds=seed.alternate_rows(rows)
        labels=seed.delete_groups(rows)
        expected=[int(hashlib.sha256(("pixart-fid-second-seed-v1/"+r["id"]).encode()).hexdigest()[:16],16)%2**31 for r in rows]
        self.assertEqual([r["seed"] for r in seeds],expected)
        self.assertEqual(len(set(expected)),40)
        self.assertFalse(set(expected)&set(range(40)))
        self.assertEqual(Counter(labels),{g:4 for g in range(10)})
        self.assertTrue(np.array_equal(seed.delete_groups(rows[::-1])[::-1],labels))
        for g in range(10):
            self.assertEqual(len({r["category"] for i,r in enumerate(rows) if labels[i]==g}),4)
        self.assertEqual([dict(r,seed=rows[i]["seed"]) for i,r in enumerate(seeds)],rows)
        with self.assertRaisesRegex(ValueError,"collision"):
            seed.alternate_rows(rows+rows[:1])

    def test_pooled_real_fid_and_prompt_deletion_use_both_seeds(self):
        rng=np.random.default_rng(1919)
        labels=seed.delete_groups(self.rows())
        real=rng.normal(size=(91,6))
        # Deliberately choose opposite shifts: the pooled covariance changes as well as the mean.
        original={"center":rng.normal(2,1,(40,6)), "endpoint":rng.normal(.1,1,(40,6))}
        alt={"center":rng.normal(-2,1,(40,6)), "endpoint":rng.normal(3,1,(40,6))}
        got=seed.analyze(original,alt,real,labels)
        def delta(x,keep):
            return seed.fid_terms(x["endpoint"][keep],real)["fid"]-seed.fid_terms(x["center"][keep],real)["fid"]
        combined={a:np.vstack([original[a],alt[a]]) for a in seed.ARMS}
        for g in range(10):
            mask=labels!=g
            expected=[delta(original,mask),delta(alt,mask),delta(combined,np.tile(mask,2))]
            for k,v in zip(("original","alternate","pooled"),expected):
                self.assertAlmostEqual(got["delta"][k]["deleted"][g],v)
            self.assertAlmostEqual(got["delta"]["alternate_minus_original"]["deleted"][g],expected[1]-expected[0])
        naive=(got["scores"]["original"]["center"]["fid"]+got["scores"]["alternate"]["center"]["fid"])/2
        self.assertGreater(abs(got["scores"]["pooled"]["center"]["fid"]-naive),1.)
        self.assertEqual(got["winners"]["original"],"endpoint")
        self.assertFalse(got["alternate_sign_replicated"])
        identical={a:original["center"] for a in seed.ARMS}
        tied=seed.analyze(identical,identical,real,labels)
        self.assertEqual(tied["winners"],dict(original="center",pooled="center"))
        self.assertEqual(tied["delta"]["pooled"]["t95"],[0.,0.])

    def test_atomic_observation_rejects_seed_and_image_changes(self):
        with TemporaryDirectory() as base:
            path=Path(base)/"row"
            r=self.rows()[0]
            class Deploy:
                calls=0
                def activate(self,arm): pass
                def image(self,arm,row):
                    self.calls+=1
                    return Image.new("RGB",(1024,1024))
            deploy=Deploy()
            with self.assertRaises(FileNotFoundError):
                seed.commit_image(path,r,"center","run","weights")
            png,original=seed.commit_image(path,r,"center","run","weights",deploy)
            self.assertEqual(seed.commit_image(path,r,"center","run","weights",deploy)[1],original)
            with self.assertRaisesRegex(ValueError,"receipt"):
                seed.commit_image(path,dict(r,seed=123),"center","run","weights",deploy)
            png.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"receipt"):
                seed.commit_image(path,r,"center","run","weights",deploy)
            self.assertEqual(deploy.calls,1)

    def test_no_duplicate_completed_arm_after_interruption_and_no_gpu_replay(self):
        with TemporaryDirectory(dir=seed.ROOT) as base, ExitStack() as stack:
            root=Path(base)
            out=root/"seed"
            prior=root/"fd"
            rows=seed.alternate_rows(self.rows())[:4]
            setup=dict(physical=dict(center="C",endpoint="E"),embeddings="emb",scorer={"mode":"clean"},settings={"fixture":True})
            seed.record(out/"implementation.json",{"fixture":True})
            layout={"layout_sha256":"fixed","layers":280}
            seed.record(prior/"fit/completion.json",{"native_validation":layout})
            stack.enter_context(patch.object(seed,"OUT",out))
            stack.enter_context(patch.object(seed.fd,"OUT",prior))
            calls=[]
            interrupted=[True]
            class Deploy:
                def __init__(self,*args,**kwargs): pass
                def activate(self,a): pass
                class native:
                    transformer=None
                def image(self,arm,row):
                    if interrupted[0] and len(calls)==3:
                        raise RuntimeError("interrupted")
                    calls.append((arm,row["id"]))
                    return Image.new("RGB",(1024,1024),(len(calls),0,0))
            class Fixed:
                def __init__(self,p): self.validation=layout
                def enabled(self): return nullcontext()
            class Scorer:
                def __init__(self,**kwargs): pass
                def fid_features(self,paths):
                    mat=np.zeros((len(paths),2048),dtype=np.float32)
                    for i,p in enumerate(paths):
                        with Image.open(p) as im: mat[i,0]=im.getpixel((0,0))[0]
                    return mat
            stack.enter_context(patch.object(seed.parent,"runtime"))
            stack.enter_context(patch.object(seed,"physical_weights",return_value=({},setup["physical"])))
            stack.enter_context(patch.object(seed.parent,"FixedPixArtDown",Fixed))
            stack.enter_context(patch.object(seed.grid,"Deployment",Deploy))
            stack.enter_context(patch.object(seed.grid,"ImageEvaluator",Scorer))
            with self.assertRaisesRegex(RuntimeError,"interrupted"):
                seed.alternate_banks(rows,setup,True)
            self.assertEqual(len(calls),3)
            interrupted[0]=False
            banks,archives,receipt=seed.alternate_banks(rows,setup,True)
            self.assertEqual(len(calls),2*len(rows))
            self.assertEqual(len(set(calls)),len(calls))
            with patch.object(seed.parent,"runtime",side_effect=AssertionError("GPU during replay")):
                more,again,h=seed.alternate_banks(rows,setup,False)
                self.assertEqual((archives,receipt),(again,h))
                for a in seed.ARMS:
                    self.assertTrue(np.array_equal(banks[a],more[a]))
                (seed.ROOT/archives["endpoint"]["path"]).unlink()
                with self.assertRaises(FileNotFoundError):
                    seed.alternate_banks(rows,setup,False)
            self.assertEqual(len(calls),2*len(rows))

    def test_ordinary_confirmation_replays_measured_weights_and_one_clock(self):
        with TemporaryDirectory(dir=seed.ROOT) as base, ExitStack() as stack:
            root=Path(base)
            for key,mod in (("parent",seed.parent),("endpoint",seed.poll),("fd",seed.fd)):
                stack.enter_context(patch.object(mod,"OUT",root/key))
            parent,poll,fd=seed.parent,seed.poll,seed.fd
            rows=[dict(id=f"p{i}",filename=f"p{i}",seed=i,prompt=str(i),category=str(i%10)) for i in range(400)]
            spec={"panels":{"confirm":{"manifest":"fixed"}},"center":seed.POINTS["center"],"scorer":{"mode":"clean"}}
            physical=dict(center="C",endpoint="E")
            packed={parent.BASE:"B",parent.CENTER:"C",poll.POLL:"E",poll.EXTRAPOLATED:"S"}
            controls={poll.EXTRAPOLATED:[.25,.25]}
            pts={parent.BASE:[0.,0.],parent.CENTER:seed.POINTS["center"],poll.POLL:seed.POINTS["endpoint"],**controls}
            for mod in (parent,fd):
                seed.record(mod.OUT/"confirm/completion.json",{"fixture":True})
            seed.record(poll.OUT/"implementation.json",{"fixture":True})
            seed.record(poll.OUT/"fit.json",{"winner_physical":"E"})
            fit_sha=seed.digest(poll.OUT/"fit.json")
            seed.record(poll.OUT/"search/selection.json",dict(fit=fit_sha,winner=poll.POLL,
                scores={poll.POLL:{"fid":1.},parent.CENTER:{"fid":2.}},gains=seed.POINTS["endpoint"],
                points=pts,physical={r:packed[r] for r in poll.ROLES},selected_physical="E"))
            folder=poll.OUT/"confirm"
            rng=np.random.default_rng(124)
            real=rng.normal(size=(400,2))
            center,endpoint=(real+rng.normal(scale=.5,size=real.shape) for _ in range(2))
            feats=parent.OUT/"confirm/features"
            feats.mkdir(parents=True)
            for name,vals in (("reference",real),(parent.CENTER,center),(poll.POLL,endpoint)):
                np.savez(feats/(name+".npz"),features=vals)
            real_sha=seed.digest(feats/"reference.npz")
            catalog={"S":(center,feats.parent,"unused","unused")}
            sources={}
            for role,vals in ((parent.CENTER,center),(poll.POLL,endpoint)):
                p=feats/(role+".npz"); sha=seed.digest(p); catalog[packed[role]]=(vals,feats.parent,role,sha)
                sources[role]=dict(physical=packed[role],features=str(p.relative_to(seed.ROOT)),feature_sha256=sha)
            peers={"fixture":"complete"}
            fixed={r:packed[r] for r in poll.ROLES}
            common=dict(impl=seed.digest(poll.OUT/"implementation.json"),fit=fit_sha,manifest="fixed",peers=peers,
                        selection=seed.digest(poll.OUT/"search/selection.json"),stage="confirm",points=pts,physical=fixed,
                        reference_sha256=real_sha,reduction="ordinary")
            seed.record(folder/"execution.json",dict(**common,embeddings="emb",generated=[]))
            run=seed.digest(folder/"execution.json")
            median={a:1.+i for i,a in enumerate(poll.ROLES)}
            clock=dict(run=run,warmup=3,timed=10,order=seed.grid.timing_order(rows,list(poll.ROLES)),
                samples={a:[dict(id=r["id"],seed=r["seed"],seconds=v) for r in rows[3:13]] for a,v in median.items()},
                median_seconds=median)
            clock_file=folder/"latency.json"
            seed.record(clock_file,clock)
            timing=dict(path=str(clock_file.relative_to(seed.ROOT)),sha256=seed.digest(clock_file),seconds=median,
                        arm={a:a for a in poll.ROLES},session=run)
            matched=seed.paired_estimates(endpoint,center,real,seed.groups(rows))
            scores={k:seed.fid_terms(x,real) for k,x in ((parent.CENTER,center),(poll.POLL,endpoint))}
            complete=dict(**common,status="measured",run=run,n=400,new_images=0,sources=sources,scores=scores,
                          timing=timing,contrasts={parent.CENTER:matched})
            seed.record(folder/"completion.json",complete)
            stack.enter_context(patch.object(seed,"embedding_receipt",return_value="emb"))
            stack.enter_context(patch.object(poll.ev,"peer_banks",return_value=(catalog,real,real_sha,controls,peers)))
            stack.enter_context(patch.object(parent,"packed_weights",return_value=({}, {}, packed)))
            stack.enter_context(patch.object(parent,"runtime",side_effect=AssertionError("GPU during ordinary evaluation")))
            got=seed.ordinary(spec,rows,physical)
            self.assertEqual(got["endpoint_minus_center"],matched)
            self.assertEqual(got["timing"]["seconds"],dict(center=median[parent.CENTER],endpoint=median[poll.POLL]))
            clock["samples"][poll.POLL][0]["seed"]=-1
            seed.record(clock_file,clock)
            timing["sha256"]=seed.digest(clock_file)
            seed.record(folder/"completion.json",complete)
            with self.assertRaisesRegex(ValueError,"timing"):
                seed.ordinary(spec,rows,physical)

    def test_missing_confirmation_receipt_cannot_start_generation(self):
        with TemporaryDirectory() as base, ExitStack() as stack:
            for key,module in (("parent",seed.parent),("endpoint",seed.poll),("fd",seed.fd)):
                stack.enter_context(patch.object(module,"OUT",Path(base)/key))
            with patch.object(seed.poll.ev,"peer_banks",side_effect=AssertionError("premature ordinary read")):
                with self.assertRaises(FileNotFoundError):
                    seed.ordinary({},[],{})
                seed.record(seed.parent.OUT/"confirm/completion.json",{})
                with self.assertRaises(FileNotFoundError):
                    seed.ordinary({},[],{})


if __name__=="__main__":
    unittest.main()
