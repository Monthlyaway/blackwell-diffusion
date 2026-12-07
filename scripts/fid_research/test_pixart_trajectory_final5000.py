"""CPU regression for trajectory promotion, fresh scoring and physical grid control reuse."""
from contextlib import ExitStack, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import pixart_trajectory_final5000 as final
from pixart_terminal_gradient import digest,record
from search_fid_features import fid_terms
from test_pixart_kv_fid_search import PixelScorer


BASE,CENTER,MIXED = final.BASE,final.CENTER,final.MIXED
FULL='full_0'
OLD_CENTER='half_keys_values'
ROLES={'full':FULL,BASE:BASE,CENTER:CENTER,MIXED:MIXED}


class FakeDeployment:
    offsets={FULL:1,CENTER:2,OLD_CENTER:2,BASE:3,MIXED:4}

    def __init__(self,weights,mixed):
        assert BASE in weights and mixed
        self.current=None

    def activate(self,arm):
        self.current=arm

    def image(self,arm,row):
        assert self.current == arm
        return Image.new('RGB',(1024,1024),(row['seed']+self.offsets[arm],0,0))


class FinalTrajectory(unittest.TestCase):
    def test_gate_distinct_and_better_than_both(self):
        hashes={a:a for a in (FULL,CENTER,BASE)}
        scores={FULL:1.,CENTER:2.,BASE:3.}
        sec={FULL:1.05,CENTER:.99,BASE:1.}
        self.assertTrue(final.gate(ROLES,hashes,scores,sec))
        for key in (BASE,CENTER):
            self.assertFalse(final.gate(ROLES,dict(hashes,**{FULL:hashes[key]}),scores,sec))
            self.assertFalse(final.gate(ROLES,hashes,dict(scores,**{key:1.}),sec))
        self.assertFalse(final.gate(ROLES,hashes,scores,dict(sec,**{FULL:1.0501})))
        with self.assertRaises(ValueError):
            final.gate(ROLES,hashes,dict(scores,**{FULL:np.nan}),sec)

    def test_covariance_scores_and_all_paired_omissions(self):
        rng=np.random.default_rng(51)
        real=rng.standard_normal((50,5))
        banks={a:real+rng.standard_normal(real.shape)*.25 for a in ROLES.values()}
        labels=np.tile(np.arange(10),5)
        result=final.estimates(banks,real,labels,ROLES)
        for i,table in enumerate([result['scores'],*result['deleted_scores']]):
            keep=slice(None) if i==0 else labels!=(i-1)
            for a,b in banks.items():
                want=fid_terms(b[keep],real[keep])
                self.assertAlmostEqual(table[a]['fid'],want['fid'],places=9)
        for left,right in final.PAIRS:
            c=result['contrasts'][f'{left}_minus_{right}']
            scores=result['scores']
            self.assertAlmostEqual(c['delta'],scores[ROLES[left]]['fid']-scores[ROLES[right]]['fid'])
            self.assertEqual(len(c['delete_group_deltas']),10)

    def test_freeze_replays_the_heldout_gate_and_catches_edited_fid(self):
        with ExitStack() as ctx:
            root=Path(ctx.enter_context(TemporaryDirectory()))
            study=final.study
            parent=root/'train'
            ctx.enter_context(patch.object(study,'OUT',parent))
            ctx.enter_context(patch.object(study,'implementation',return_value='impl'))
            ctx.enter_context(patch.object(final,'OUT',root/'final'))
            ctx.enter_context(patch.object(final.previous.fit,'OUT',root/'cal'))
            record(final.previous.fit.OUT/'completion.json',{})
            record(final.OUT/'protocol.json',{})
            rows=[dict(id=str(i),category=str(i%10),seed=i) for i in range(400)]
            panels=dict(fit=rows[:40],search=rows[:100],confirm=rows)
            spec=dict(center=[.5,.5],calibration=digest(final.previous.fit.OUT/'completion.json'),
                      panels={k:dict(manifest=k) for k in panels},scorer={})
            gradients={'full':[1.,.5],'terminal':[.1,1.]}
            points=study.proposals(spec['center'],gradients)
            aliases={a:a for a in points}
            hashes={a:'hash'+a for a in points}
            ctx.enter_context(patch.object(study,'packed_weights',return_value=({},aliases,hashes)))
            record(parent/'fit/execution.json',dict(impl='impl',rows=[r['id'] for r in panels['fit']]))
            record(parent/'fit/completion.json',dict(n=40,run=digest(parent/'fit/execution.json'),
                   points=points,full_gradient=gradients['full'],terminal_gradient=gradients['terminal']))
            fit=digest(parent/'fit/completion.json')
            pristine={}
            ctx.enter_context(patch.object(final.grid,'measure',side_effect=lambda folder,*a:({},pristine[folder.name])))
            def stage(name,roles,quality,sel):
                folder=parent/name
                record(folder/'execution.json',dict(impl='impl',fit=fit,roles=roles,physical=hashes,
                       manifest=name,selection=sel,deterministic_reduction=name=='search',device='RTX 5090'))
                out=dict(n=len(panels[name]),run=digest(folder/'execution.json'),scores={a:dict(fid=q) for a,q in quality.items()})
                pristine[name]=out
                return out
            searchscore={BASE:.9,CENTER:2.,FULL:1.8,'full_1':2.1,'terminal_0':1.7,'terminal_1':3.}
            search=stage('search',aliases,searchscore,None)
            winners=study.choose(points,aliases,search['scores'])
            self.assertEqual(winners,{'full':FULL,'terminal':'terminal_0'})
            record(parent/'search/selection.json',dict(**search,fit=fit,points=points,winners=winners,aliases=aliases,physical=hashes))
            sel=digest(parent/'search/selection.json')
            roles={BASE:BASE,CENTER:CENTER,**winners,MIXED:MIXED}
            for value,advance in [(1.8,True),(1.95,False)]:
                c=stage('confirm',roles,{BASE:2.,CENTER:1.9,FULL:value,'terminal_0':1.7,MIXED:1.6},sel)
                arms=list(roles.values())
                sec=dict.fromkeys(arms,1.)
                timing=parent/'confirm/latency.json'
                record(timing,dict(run=c['run'],order=final.grid.timing_order(rows,arms),warmup=3,timed=10,
                       samples={a:[dict(id=r['id'],seed=r['seed'],seconds=1.) for r in rows[3:13]] for a in arms},
                       median_seconds=sec))
                completion=dict(**c,roles=roles,status='measured',points=points,latency=digest(timing),seconds=sec,selection=sel)
                record(parent/'confirm/completion.json',completion)
                decision,_=final.freeze({},spec,panels)
                self.assertEqual(decision['advance'],advance)
                self.assertEqual(decision['roles'],ROLES)
            completion['scores']={**completion['scores'],FULL:{'fid':1.}}
            record(parent/'confirm/completion.json',completion)
            with self.assertRaisesRegex(ValueError,'does not reproduce'):
                final.freeze({},spec,panels)

    def fixture(self,ctx):
        root=Path(ctx.enter_context(TemporaryDirectory()))
        grid=final.grid
        prev=final.previous
        out,old,src,cal=(root/k for k in ['new','old','grid','calibration'])
        for p in (out,old,src,cal):
            p.mkdir()
        ctx.enter_context(patch.object(final,'OUT',out))
        ctx.enter_context(patch.object(grid,'OUT',src))
        ctx.enter_context(patch.object(prev,'OUT',old))
        ctx.enter_context(patch.object(prev.fit,'OUT',cal))
        ctx.enter_context(patch.multiple(grid,Deployment=FakeDeployment,ImageEvaluator=PixelScorer,exclusive=lambda:None,
            bind=lambda protocol:'impl',complete_references=lambda rows:'archive',score_precision=nullcontext))
        ctx.enter_context(patch.multiple(final.study,embeddings=lambda rows:'emb',runtime=lambda:None))
        ctx.enter_context(patch.multiple(grid.torch.cuda,get_device_name=lambda:'RTX 5090 fixture',synchronize=lambda:None))
        rows=[dict(id=str(i),seed=i,filename=str(i),category='fixture',prompt=f'prompt{i}',reference_image=str(root/f'{i}.png'))
              for i in range(20)]
        for r in rows:
            Image.new('RGB',(4,4),(r['seed'],0,0)).save(r['reference_image'])
        record(src/'protocol.json',{})
        record(src/'selection.json',dict(winner=OLD_CENTER,gains=[.5,.5]))
        for k in ('confirmation','latency','completion'):
            record(src/(k+'.json'),{})
        (cal/'weights.safetensors').write_bytes(b'weights')
        spec=dict(scorer={'mode':'clean'},settings={},archive_sha256='archive',grid_implementation='impl',manifest='manifest')
        record(old/'protocol.json',dict(scorer=spec['scorer'],settings={},final_manifest_sha256='manifest',parent_implementation_sha256='impl'))
        spec['prior_final_protocol']=digest(old/'protocol.json')
        record(out/'protocol.json',spec)
        decision=dict(roles=ROLES,weights_sha256={a:a for a in (FULL,CENTER,BASE)})
        record(out/'selection.json',decision)
        weights={a:{} for a in (FULL,CENTER,BASE)}
        original=final.estimates
        ctx.enter_context(patch.object(final,'estimates',side_effect=lambda banks,r,l,roles:
            original({a:v[:,:2] for a,v in banks.items()},r[:,:2],l,roles)))
        return out,old,src,cal,rows,spec,decision,weights

    def make_old(self,old,src,cal,rows,spec):
        old_roles={BASE:BASE,'fid':OLD_CENTER,MIXED:MIXED}
        hashes={BASE:BASE,OLD_CENTER:CENTER}
        record(old/'selection.json',dict(roles=old_roles,advance=True,weights_sha256=hashes,gains=[.5,.5],
            fit_checkpoint_sha256=digest(cal/'weights.safetensors'),parent_files_sha256={
                k:digest(src/(k+'.json')) for k in ('selection','confirmation','latency','completion')}))
        sel=digest(old/'selection.json')
        record(old/'execution.json',dict(roles=old_roles,arms=list(old_roles.values()),gpu='RTX 5090 fixture',
            embeddings_sha256='emb',references_sha256=final.study.objhash([digest(Path(r['reference_image'])) for r in rows]),
            weights_sha256=hashes,protocol_sha256=spec['prior_final_protocol'],selection_sha256=sel))
        run=digest(old/'execution.json')
        _,proof=final.previous.banks_for(rows,list(old_roles.values()),run,spec['scorer'],FakeDeployment({BASE:{}},True))
        record(old/'latency.json',{})
        lat=digest(old/'latency.json')
        record(old/'confirmation.json',dict(n=len(rows),run=run,roles=old_roles,selection_sha256=sel,latency_sha256=lat,**proof))
        record(old/'completion.json',dict(n=len(rows),status='measured',run=run,protocol_sha256=spec['prior_final_protocol'],
            selection_sha256=sel,latency_sha256=lat,confirmation_sha256=digest(old/'confirmation.json')))

    def test_verified_physical_controls_and_fresh_four_way_clock(self):
        with ExitStack() as ctx:
            out,old,src,cal,rows,spec,decision,weights=self.fixture(ctx)
            self.make_old(old,src,cal,rows,spec)
            final.measured(spec,rows,decision,weights)
            result=final.read(out/'confirmation.json')
            self.assertEqual(result['reuse']['mode'],'verified_grid5000')
            self.assertEqual(result['fresh']['fresh_arms'],[FULL])
            self.assertEqual(result['reuse']['mapping'],{BASE:BASE,CENTER:OLD_CENTER,MIXED:MIXED})
            self.assertEqual(set(result['feature_sha256']),{'reference',*ROLES.values()})
            for a in ROLES.values():
                self.assertAlmostEqual(result['scores'][a]['fid'],FakeDeployment.offsets[a]**2)
                self.assertEqual(len(final.read(out/'latency.json')['samples'][a]),10)
            self.assertAlmostEqual(result['contrasts']['full_minus_grid_center']['delta'],-3.)
            h=digest(out/'confirmation.json')
            final.measured(spec,rows,decision,weights)
            self.assertEqual(h,digest(out/'confirmation.json'))
            (old/'ordinary/images'/OLD_CENTER/'0.png').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'failed revalidation'):
                final.measured(spec,rows,decision,weights)

    def test_unavailable_or_corrupt_grid_regenerates_every_arm(self):
        for corrupt in (False,True):
            with self.subTest(corrupt=corrupt),ExitStack() as ctx:
                out,old,src,cal,rows,spec,decision,weights=self.fixture(ctx)
                if corrupt:
                    self.make_old(old,src,cal,rows,spec)
                    (old/'ordinary/images'/BASE/'0.png').write_bytes(b'wrong')
                final.measured(spec,rows,decision,weights)
                result=final.read(out/'confirmation.json')
                self.assertEqual(result['reuse']['mode'],'fresh')
                self.assertEqual(set(result['fresh']['fresh_arms']),set(ROLES.values()))
                if not corrupt:
                    self.make_old(old,src,cal,rows,spec)
                    final.measured(spec,rows,decision,weights)
                    self.assertEqual(final.read(out/'reuse.json')['mode'],'fresh')


if __name__=='__main__':
    unittest.main()
