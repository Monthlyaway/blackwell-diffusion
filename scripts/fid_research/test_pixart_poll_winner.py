"""CPU checks for observed-endpoint selection, canonical feature reuse and explicit timing provenance."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import pixart_poll_winner as poll


class TestPollWinner(unittest.TestCase):
    def test_fid40_poll_and_fid100_acceptance(self):
        scores=dict(zip(poll.OPTIONS,(10.,11.,15.,8.,12.),strict=True))
        self.assertEqual(poll.policy_winner(scores),"v_minus")
        self.assertEqual(poll.policy_winner(dict(scores,k_minus=8.)),poll.CENTER)
        self.assertEqual(poll.policy_winner(dict(scores,grid_center=8.)),poll.CENTER)
        with self.assertRaises(ValueError):
            poll.policy_winner(dict(scores,k_minus=np.nan))
        for x,w in [(10.,poll.CENTER),(10.1,poll.CENTER),(8.,poll.POLL)]:
            s={poll.POLL:{"fid":x},poll.CENTER:{"fid":10},poll.EXTRAPOLATED:{"fid":0.1}}
            self.assertEqual(poll.query_winner(s),w)

    def setUp(self):
        self.stack=ExitStack()
        self.addCleanup(self.stack.close)
        self.tmp=TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.own,self.full,self.fd=[self.root/t for t in ("poll","full","fd")]
        for mod,field,p in ((poll,"OUT",self.own),(poll.parent,"OUT",self.full),(poll.fd,"OUT",self.fd),
                            (poll.parent,"ROOT",self.root)):
            self.stack.enter_context(patch.object(mod,field,p))
        self.center=[.5,.5]
        self.endpoint=[.5,.375]
        self.extrapolated=[.375,.25]
        self.rows=[dict(id=str(i),filename=str(i),prompt=f"p{i}",category=str(i%10),seed=i) for i in range(400)]
        self.panels={"search":self.rows[:100],"confirm":self.rows}
        self.spec=dict(center=self.center,panels={s:{"manifest":s} for s in self.panels},scorer={})
        self.scores40=dict(zip(poll.OPTIONS,(239.7,240.1,246.3,234.8,242.2),strict=True))
        self.points={poll.parent.BASE:[0.,0.],poll.CENTER:self.center,**poll.fd.probes(self.center)}
        write=poll.record
        for row in self.rows:
            path=self.root/"artifacts/embeddings/pixart"/(poll.parent.encoder_cache_key(row)+".pt")
            write(path,row["id"])
        write(self.own/"protocol.json",{})
        write(self.fd/"fit/completion.json",dict(center_fid=self.scores40[poll.CENTER],
            endpoint_fids={k:self.scores40[k] for k in poll.fd.PROBES},physical=self.hashes(self.points)))
        self.fit=dict(protocol=poll.digest(self.own/"protocol.json"),peer_fit=poll.digest(self.fd/"fit/completion.json"),
            scores=self.scores40,winner="v_minus",points=self.points,physical=self.hashes(self.points),
            gains=self.endpoint,winner_physical=self.hashes(self.points)["v_minus"])
        write(self.own/"fit.json",self.fit)
        self.rng=np.random.default_rng(71)
        self.ref={s:self.rng.normal(size=(len(r),3)) for s,r in self.panels.items()}

    def hashes(self,points):
        return {a:str(tuple(p)) for a,p in points.items()}

    def weights(self,points):
        h=self.hashes(points)
        seen={}
        aliases={a:seen.setdefault(v,a) for a,v in h.items()}
        return {a:{} for a in seen.values()},aliases,h

    def mock(self,obj,name,**kwargs):
        return self.stack.enter_context(patch.object(obj,name,**kwargs))

    def clock(self,folder,run,arms):
        arr={a:1.1+i*.1 for i,a in enumerate(arms)}
        points={a:[dict(id=r["id"],seed=r["seed"],seconds=v) for r in self.rows[3:13]] for a,v in arr.items()}
        poll.record(folder/"latency.json",dict(run=run,warmup=3,timed=10,order=poll.grid.timing_order(self.rows,arms),
                                            median_seconds=arr,samples=points))
        return arr

    def peer_clock(self):
        folder=self.fd/"confirm"
        poll.record(folder/"execution.json",{})
        run=poll.digest(folder/"execution.json")
        selection=self.fd/"search/selection.json"
        poll.record(selection,{})
        h=self.hashes(dict(secant=self.extrapolated,grid_center=self.center,full=self.center))
        seconds=self.clock(folder,run,["secant",poll.CENTER])
        poll.record(folder/"completion.json",dict(run=run,selection=poll.digest(selection),status="measured",n=400,
                    physical=h,latency=poll.digest(folder/"latency.json"),seconds=dict(seconds,full=seconds[poll.CENTER])))

    def setup_measurement(self,query_offset):
        def catalog(stage,spec,rows,embeddings):
            ref=self.ref[stage]
            name={poll.CENTER:"center",poll.EXTRAPOLATED:"fd"}
            ctrl={poll.CENTER:self.center,poll.EXTRAPOLATED:self.extrapolated}
            vals={poll.CENTER:.4,poll.EXTRAPOLATED:.15}
            bank={h:(ref+vals[a],self.fd/stage,name[a],stage+name[a]) for a,h in self.hashes(ctrl).items()}
            return bank,ref,stage+"_real",ctrl,{"fd":"receipt","parent":"receipt2"}
        self.mock(poll.ev,"peer_banks",side_effect=catalog)
        self.mock(poll.parent,"packed_weights",side_effect=self.weights)
        runtime=self.mock(poll.parent,"runtime")
        deploy=self.mock(poll.grid,"Deployment")
        self.mock(poll.parent,"FixedPixArtDown")
        def bank(folder,rows,arms,run,scorer,d):
            stage=folder.name
            self.assertEqual(arms,[poll.POLL])
            return {poll.POLL:self.ref[stage]+(query_offset if stage=="search" else .2),"reference":self.ref[stage]+3}, {
                "feature_sha256":{poll.POLL:stage+"p","reference":stage+"different_reference"}}
        measure=self.mock(poll.grid,"measure",side_effect=bank)
        def fresh(folder,deploy,rows,arms,run):
            self.assertEqual(len(arms),3)
            return self.clock(folder,run,arms)
        bench=self.mock(poll.grid,"benchmark",side_effect=fresh)
        return runtime,deploy,measure,bench

    def apply(self,stage):
        poll.evaluate(stage,self.spec,self.panels[stage],"impl")
        return poll.read(self.own/stage/("selection.json" if stage=="search" else "completion.json"))

    def test_published_fit_cannot_substitute_its_own_fid40_scores(self):
        bad=dict(self.fit,scores=dict(self.scores40,v_minus=110.))
        poll.record(self.own/"fit.json",bad)
        with self.assertRaisesRegex(ValueError,"Observed-endpoint fit changed"):
            self.apply("search")

    def test_center_wins_borrows_both_quality_and_physical_fd_session(self):
        _,_,measure,bench=self.setup_measurement(.9)
        self.peer_clock()
        search=self.apply("search")
        self.assertEqual((search["winner"],search["new_images"]),(poll.CENTER,100))
        out=self.apply("confirm")
        self.assertEqual(out["n"],400)
        self.assertEqual(out["new_images"],0)
        self.assertEqual(out["timing"]["scope"],"reused physical FD session")
        self.assertEqual(out["timing"]["new_timed_calls"],0)
        self.assertEqual(out["timing"]["seconds"][poll.POLL],out["timing"]["seconds"][poll.CENTER])
        self.assertEqual(out["contrasts"][poll.CENTER]["full"]["delta"]["fid"],0.)
        measure.assert_called_once()
        bench.assert_not_called()
        previous=poll.read(self.fd/"confirm/completion.json")
        previous["seconds"]["secant"]+=3
        poll.record(self.fd/"confirm/completion.json",previous)
        with self.assertRaisesRegex(ValueError,"published times"):
            self.apply("confirm")

    def test_distinct_winner_uses_only_its_images_and_retimes_all(self):
        runtime,deploy,measure,bench=self.setup_measurement(.12)
        search=self.apply("search")
        self.assertEqual(search["winner"],poll.POLL)
        self.assertAlmostEqual(search["scores"][poll.POLL]["fid"],3*.12**2)
        self.assertAlmostEqual(search["scores"][poll.EXTRAPOLATED]["fid"],3*.15**2)
        out=self.apply("confirm")
        self.assertEqual(out["new_images"],400)
        self.assertEqual(out["timing"]["scope"],"new endpoint-policy session")
        self.assertEqual(out["timing"]["new_timed_calls"],30)
        self.assertEqual(out["timing"]["new_warmup_calls"],9)
        self.assertEqual(set(out["contrasts"]),{poll.CENTER,poll.EXTRAPOLATED})
        self.assertAlmostEqual(out["contrasts"][poll.EXTRAPOLATED]["full"]["delta"]["fid"],3*(.2**2-.15**2))
        self.assertEqual((runtime.call_count,deploy.call_count,measure.call_count,bench.call_count),(2,2,2,1))

    def test_same_weight_as_fd_uses_verified_fd_measurements_and_no_gpu(self):
        self.extrapolated=self.endpoint
        runtime,deploy,measure,bench=self.setup_measurement(None)
        self.peer_clock()
        sel=self.apply("search")
        self.assertEqual((sel["winner"],sel["new_images"]),(poll.POLL,0))
        out=self.apply("confirm")
        self.assertEqual(out["physical"][poll.POLL],out["physical"][poll.EXTRAPOLATED])
        self.assertEqual(out["timing"]["arm"][poll.POLL],"secant")
        self.assertEqual(out["timing"]["new_warmup_calls"],0)
        for obj in (runtime,deploy,measure,bench):
            obj.assert_not_called()
        bad=dict(out,scores=dict(out["scores"]))
        bad["scores"][poll.POLL]=dict(out["scores"][poll.POLL],fid=1000.)
        poll.record(self.own/"confirm/completion.json",bad)
        with self.assertRaisesRegex(ValueError,"Published endpoint-policy"):
            self.apply("confirm")


if __name__=="__main__":
    unittest.main()
