"""CPU tests of the physical finite-difference estimator, routing, and holdout reuse."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import pixart_gain_finite_difference as fd
from pixart_fid_cotangent import fid_cotangent


class ControlTests(unittest.TestCase):
    def test_exact_fid_vs_projected_center_cotangent(self):
        rng=np.random.default_rng(418)
        center=rng.normal(size=(6,4))
        real=rng.normal(size=(9,4))
        derivatives=rng.normal(size=(2,6,4))*.2
        u=np.array([.5,.5])
        bank={k:center+np.tensordot(np.array(p)-u,derivatives,axes=1) for k,p in fd.probes(u).items()}
        scores={k:fd.fid_terms(x,real)["fid"] for k,x in bank.items()}
        _,cot=fid_cotangent(center,real)
        raw,linear=fd.secants(scores,bank,cot)
        np.testing.assert_allclose(linear,np.einsum("ij,kij->k",cot,derivatives),rtol=1e-12,atol=1e-12)
        self.assertTrue(np.all(np.sign(raw)==np.sign(linear)))
        self.assertLess(np.linalg.norm(np.subtract(raw,linear)),.001)
        self.assertIsNone(fd.cosine(raw,[0.,0.]))
        np.testing.assert_allclose(fd.candidate_points(u,[2.,-1.])["secant_1"],[0,.75])
        self.assertEqual(fd.candidate_points(u,[0.,0.])["secant_1"],[.5,.5])

    def test_physical_aliases_ties_and_first_eligible(self):
        mapping,needed=fd.routing(["secant","center","full"],{"secant":"b","center":"a","full":"b"},{"a":"grid_center"})
        self.assertEqual(needed,["secant"])
        self.assertEqual(mapping,{"secant":("new","secant"),"center":("parent","grid_center"),"full":("new","secant")})
        self.assertEqual(fd.winner({k:{"fid":1.} for k in fd.OPTIONS}),fd.CENTER)
        self.assertEqual(fd.winner({fd.CENTER:{"fid":2.},"secant_0":{"fid":1.},"secant_1":{"fid":1.}}),"secant_0")

    def test_existing_rows_must_match_execution_and_png(self):
        with TemporaryDirectory() as temp,patch.object(fd.parent,"OUT",Path(temp)):
            folder=Path(temp)/"fit"
            row={"id":"a","filename":"one","seed":11}
            self.assertIsNone(fd.center_images([row],"impl","emb"))
            execution=folder/"execution.json"
            fd.record(execution,dict(impl="impl",embeddings="emb",rows=["a"],gains=[.5,.5],mode="fit"))
            img=folder/"images/one.png"
            img.parent.mkdir()
            img.write_bytes(b"hash fixture")
            fd.record(folder/"rows/one.json",dict(id="a",seed=11,png=fd.digest(img),run=fd.digest(execution)))
            self.assertEqual(fd.center_images([row],"impl","emb"),[img])
            img.write_bytes(b"altered")
            with self.assertRaises(ValueError):
                fd.center_images([row],"impl","emb")

    def test_search_parent_cache_only_does_not_generate_or_copy(self):
        with TemporaryDirectory(dir=fd.parent.ROOT) as temp:
            root=Path(temp)
            own,peer=root/"fd",root/"ste"
            row=[{"id":"fixture","category":"test"}]
            spec={"center":[.5,.5],"panels":{"search":{"manifest":"manifest"}},"scorer":{}}
            params=fd.candidate_points([.5,.5],[0.,0.])
            fd.record(own/"fit/execution.json",{})
            fd.record(own/"fit/completion.json",dict(points=params,run=fd.digest(own/"fit/execution.json"),
                                                      fid_secant={"components":[0.,0.]}))
            psel=peer/"search/selection.json"
            fd.record(psel,dict(points=params,winners={"full":fd.CENTER,"terminal":fd.CENTER},aliases={fd.CENTER:fd.CENTER}))
            fd.record(peer/"search/execution.json",{})
            features=np.arange(6,dtype=float).reshape(3,2)
            banks={"reference":features,fd.CENTER:features.copy()}
            report={"feature_sha256":{"reference":"r",fd.CENTER:"c"},"scores":{fd.CENTER:{"fid":0.}}}
            hashes={k:("b" if k==fd.BASE else "c") for k in params}
            aliases={k:(fd.BASE if k==fd.BASE else fd.CENTER) for k in params}
            with (patch.object(fd,"OUT",own),patch.object(fd.parent,"OUT",peer),
                  patch.object(fd.parent,"runtime"),patch.object(fd.parent,"embeddings",return_value="e"),
                  patch.object(fd,"verified_peer",return_value=(banks,report,{"c":fd.CENTER},psel)),
                  patch.object(fd.parent,"packed_weights",return_value=({fd.BASE:{},fd.CENTER:{}},aliases,hashes)),
                  patch.object(fd.grid,"Deployment",side_effect=AssertionError("unexpected GPU call"))):
                fd.evaluate("search",spec,row,"impl")
                fd.evaluate("search",spec,row,"impl")
                result=fd.read(own/"search/selection.json")
                self.assertEqual(result["winner"],fd.CENTER)
                self.assertEqual(result["new_images"],0)
                self.assertTrue(all(s["dataset"]=="parent" for s in result["sources"].values()))
                self.assertFalse((own/"search/features").exists())

    def test_confirmation_alias_keeps_one_fresh_timing_and_zero_fid_difference(self):
        with TemporaryDirectory(dir=fd.parent.ROOT) as tmp:
            path=Path(tmp)
            own,peer=path/"fd",path/"ste"
            center=[.5,.5]
            points=fd.candidate_points(center,[2.,1.])
            fd.record(own/"fit/execution.json",{})
            fit=own/"fit/completion.json"
            fd.record(fit,dict(points=points,run=fd.digest(own/"fit/execution.json"),fid_secant={"components":[2.,1.]}))
            parent_sel=peer/"search/selection.json"
            fd.record(parent_sel,dict(points=points,winners={"full":fd.CENTER}))
            scores={k:{"fid":10+i} for i,k in enumerate(fd.OPTIONS)}
            fd.record(own/"search/selection.json",dict(points=points,scores=scores,winner=fd.CENTER,
                                                      fit=fd.digest(fit),parent_result=fd.digest(parent_sel)))
            parent_done=peer/"confirm/completion.json"
            fd.record(parent_done,{})
            fd.record(peer/"confirm/execution.json",{})
            rows=[{"category":str(i%10),"id":str(i)} for i in range(100)]
            r=np.random.default_rng(8)
            f=r.normal(size=(100,5))
            ref=r.normal(size=(100,5))
            peer_banks={fd.CENTER:f,"reference":ref}
            peer_report={"feature_sha256":{fd.CENTER:"x","reference":"r"}}
            spec={"center":center,"scorer":{},"panels":{"confirm":{"manifest":"test"}}}
            def mock_weights(p):
                aliases={k:fd.CENTER if v==center else k for k,v in p.items()}
                return {v:{} for v in aliases.values()},aliases,{k:"c" if v==fd.CENTER else k for k,v in aliases.items()}
            with (patch.object(fd,"OUT",own),patch.object(fd.parent,"OUT",peer),
                  patch.object(fd.parent,"runtime"),patch.object(fd.parent,"embeddings",return_value="e"),
                  patch.object(fd,"verified_peer",return_value=(peer_banks,peer_report,{"c":fd.CENTER},parent_done)),
                  patch.object(fd.parent,"packed_weights",side_effect=mock_weights),
                  patch.object(fd.grid,"measure",side_effect=AssertionError("unexpected regeneration")),
                  patch.object(fd.grid,"Deployment"),patch.object(fd.grid,"benchmark") as clock):
                def timing(folder,deployment,inputs,arms,run):
                    self.assertEqual(arms,["secant"])
                    fd.record(folder/"latency.json",dict(run=run,median_seconds={"secant":1.5}))
                    return {"secant":1.5}
                clock.side_effect=timing
                fd.evaluate("confirm",spec,rows,"impl")
                done=fd.read(own/"confirm/completion.json")
                self.assertEqual(done["new_images"],0)
                self.assertEqual(set(done["seconds"].values()),{1.5})
                self.assertEqual(done["scores"]["secant"]["fid"],done["scores"]["full"]["fid"])
                for contrast in done["contrasts"].values():
                    self.assertEqual(contrast["full"]["delta"]["fid"],0.)
                clock.assert_called_once()


if __name__=="__main__":
    unittest.main()
