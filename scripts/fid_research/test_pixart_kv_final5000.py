"""CPU regression for exact feature-space FID, native promotion, final rendering and verified reuse."""
from contextlib import ExitStack, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import pixart_kv_final5000 as final
from pixart_kv_fid_search import BASE,MIXED
from pixart_terminal_gradient import digest,record
from search_fid_features import fid_terms
from test_pixart_kv_fid_search import PixelScorer


class FakeDeployment:
    def __init__(self,weights,mixed):
        assert set(weights)=={BASE,'keys'} and mixed
        self.active=None
        self.generated=0
    def activate(self,a):
        self.active=a
    def image(self,a,r):
        assert a==self.active
        self.generated+=1
        pixel=r['seed']+{BASE:2,'keys':1,MIXED:3}[a]
        return Image.new('RGB',(1024,1024),(pixel,0,0))


class FinalKV(unittest.TestCase):
    def test_feature_covariance_with_common_reference_and_deletions(self):
        rng=np.random.default_rng(12)
        n,d=100,7
        real=rng.normal(size=(n,d)).astype(np.float32)
        banks={a:real*rng.uniform(.4,1.5,size=(1,d))+rng.normal(size=(n,d))*.05 for a in [BASE,'keys',MIXED]}
        roles={BASE:BASE,'fid':'keys',MIXED:MIXED}
        labels=np.tile(np.arange(10),10)
        result=final.estimates(banks,real,labels,roles)
        for j,scores in enumerate([result['scores'],*result['deleted_scores']]):
            keep=slice(None) if j==0 else labels!=j-1
            for a,x in banks.items():
                expect=fid_terms(x[keep],real[keep])
                for k,v in scores[a].items():
                    self.assertAlmostEqual(v,expect[k],places=9)
        self.assertAlmostEqual(result['contrasts']['fid_minus_svd32']['delta'],
                               result['scores']['keys']['fid']-result['scores'][BASE]['fid'])
        self.assertTrue(final.gate(True,99.,100.,1.05,1.))
        for dist,x,m in [(False,99.,1.),(True,100.,1.),(True,99.,1.051)]:
            self.assertFalse(final.gate(dist,x,100.,m,1.))
        with self.assertRaises(ValueError):
            final.gate(True,np.nan,100.,1.,1.)

    def test_gate_replays_parent_scores_and_ignores_confirm_for_search(self):
        study=final.study
        with TemporaryDirectory() as tmp,ExitStack() as ctx:
            root=Path(tmp)
            parent,fit,out=(root/k for k in ('parent','fit','final'))
            ctx.enter_context(patch.object(study,'OUT',parent))
            ctx.enter_context(patch.object(final.fit,'OUT',fit))
            ctx.enter_context(patch.object(final,'OUT',out))
            fit.mkdir()
            (fit/'weights.safetensors').write_bytes(b'physical')
            record(fit/'completion.json',{})
            record(out/'protocol.json',{})
            original={'search_manifest_sha256':'q','confirm_manifest_sha256':'c','search_reference_ordered_sha256':'qref',
                      'confirm_reference_ordered_sha256':'cref'}
            record(parent/'protocol.json',original)
            record(parent/'implementation.json',{})
            spec=dict(parent_protocol_sha256=digest(parent/'protocol.json'),parent_implementation_sha256=digest(parent/'implementation.json'),
                      archive_sha256='archive',settings=dict(generation_matmul_tf32=False,generation_cudnn_tf32=True),scorer={})
            aliases={a:a for a in study.POINTS}
            weights={a:{} for a in aliases}
            physical={a:'weights_'+a for a in weights}
            ctx.enter_context(patch.object(final,'fit_weights',return_value=(weights,aliases,physical)))
            rows=[dict(id=str(i),filename=str(i),seed=i,category=str(i%10)) for i in range(800)]
            reports={}
            def publish(stage,arms,quality,**extra):
                folder=parent/stage
                record(folder/'execution.json',dict(stage=stage,arms=arms,protocol_sha256=spec['parent_protocol_sha256'],
                       implementation_sha256=spec['parent_implementation_sha256'],fit_sha256=digest(fit/'completion.json'),
                       archive_sha256='archive',manifest_sha256=original[stage+'_manifest_sha256'],
                       reference_sha256=original[stage+'_reference_ordered_sha256'],native_config_sha256=digest(study.CONFIG),
                       aliases=aliases,packed_weights=physical,gpu='5090 fixture',matmul_tf32=False,cudnn_tf32=True,**extra))
                report=dict(n=200 if stage=='search' else 800,run=digest(folder/'execution.json'),scores={a:{'fid':v} for a,v in quality.items()})
                reports[stage]=report
                return report
            mocked=ctx.enter_context(patch.object(study,'measure',side_effect=lambda folder,*args:({},reports[folder.name])))
            q=publish('search',list(weights),{a:(2 if a=='keys' else 3) for a in weights})
            chosen=study.choice(q,aliases,physical)
            record(parent/'selection.json',chosen)
            sh=digest(parent/'selection.json')
            roles={BASE:BASE,'fid':'keys',MIXED:MIXED}
            arms=list(roles.values())
            for selected,seconds,passed in [(1.99,1.05,True),(2.,1.,False),(1.99,1.051,False)]:
                c=publish('confirm',arms,{BASE:2.,'keys':selected,MIXED:1.},selection_sha256=sh)
                sec={BASE:1.,'keys':seconds,MIXED:1.}
                record(parent/'latency.json',dict(run=c['run'],order=study.timing_order(rows,arms),warmup=3,timed=10,
                       samples={a:[dict(id=r['id'],seed=r['seed'],seconds=v) for r in rows[3:13]] for a,v in sec.items()},median_seconds=sec))
                th=digest(parent/'latency.json')
                record(parent/'confirmation.json',dict(**c,roles=roles,median_seconds=sec,selection_sha256=sh,latency_sha256=th))
                record(parent/'completion.json',dict(status='measured',n=800,run=c['run'],unique_arms=3,selection_sha256=sh,
                       confirmation_sha256=digest(parent/'confirmation.json'),latency_sha256=th))
                self.assertEqual(final.freeze(spec,rows[:200],rows)[0]['advance'],passed)
            broken=dict(chosen,selected='values')
            record(parent/'selection.json',broken)
            with self.assertRaisesRegex(ValueError,'winner or matched gate changed'):
                final.freeze(spec,rows[:200],rows)
            self.assertEqual(mocked.call_count,8)

    def test_ordinary_render_clock_and_retry(self):
        study=final.study
        with TemporaryDirectory() as tmp,ExitStack() as ctx:
            root=Path(tmp); out=root/'run'; cache=root/'cache'; src=root/'input'
            cache.mkdir();src.mkdir();out.mkdir()
            rows=[dict(id=f'r{i}',filename=str(i),seed=i,category=str(i%2),prompt=str(i),reference_image=str(src/f'{i}.png'))
                  for i in range(20)]
            for r in rows:
                Image.new('RGB',(4,4),(r['seed'],0,0)).save(r['reference_image'])
                (cache/(study.encoder_cache_key(r)+'.pt')).write_bytes(r['id'].encode())
            spec=dict(settings=dict(generation_matmul_tf32=False,generation_cudnn_tf32=True),scorer={},parent_implementation_sha256='impl',archive_sha256='ref')
            record(out/'protocol.json',spec)
            roles={BASE:BASE,'fid':'keys',MIXED:MIXED}
            decision=dict(roles=roles,weights_sha256={'keys':'key',BASE:'base'})
            record(out/'selection.json',decision)
            ctx.enter_context(patch.multiple(final,OUT=out,register=lambda:({},[],[])))
            ctx.enter_context(patch.multiple(study,exclusive=lambda:None,Deployment=FakeDeployment,bind=lambda plan:'impl',
                 complete_references=lambda rows:'ref',encode_manifest=lambda *args,**kw:cache,ImageEvaluator=PixelScorer,score_precision=nullcontext))
            ctx.enter_context(patch.multiple(study.torch.cuda,get_device_capability=lambda:(12,0),get_device_name=lambda:'5090 fixture',synchronize=lambda:None))
            # Fixture features have one nonzero coordinate. Drop the zero coordinates in the eigensystem.
            full=final.estimates
            ctx.enter_context(patch.object(final,'estimates',side_effect=lambda x,r,l,roles:full({k:v[:,:2] for k,v in x.items()},r[:,:2],l,roles)))
            final.measured(spec,rows,decision,{BASE:{},'keys':{}})
            report=final.read(out/'confirmation.json')
            files=['execution.json','confirmation.json','latency.json']
            frozen=[digest(out/k) for k in files]
            self.assertAlmostEqual(report['contrasts']['fid_minus_svd32']['delta'],-3)
            self.assertEqual(set(report['scores']),set(roles.values()))
            self.assertEqual(len(final.read(out/'latency.json')['samples']['keys']),10)
            final.measured(spec,rows,decision,{BASE:{},'keys':{}})
            self.assertEqual(frozen,[digest(out/k) for k in files])
            run=digest(out/'execution.json')
            with patch.object(study,'ImageEvaluator',side_effect=AssertionError('audit initialized an evaluator')):
                _,proof=final.banks_for(rows,list(roles.values()),run,{})
            self.assertEqual(proof['feature_sha256'],report['feature_sha256'])
            (out/'ordinary/images/keys/0.png').write_bytes(b'damaged')
            with self.assertRaisesRegex(ValueError,'Frozen search image or receipt changed'):
                final.banks_for(rows,list(roles.values()),run,{})


if __name__=='__main__':
    unittest.main()
