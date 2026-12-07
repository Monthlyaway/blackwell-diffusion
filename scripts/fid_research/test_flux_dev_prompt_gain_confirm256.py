from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import flux_dev_prompt_gain_confirm256 as study

deploy=study.deploy


class NativePromptGain(unittest.TestCase):
    def test_gate_requires_strict_win_against_both_and_adaptive_training_winner(self):
        for winner, expected, adaptive in [('adaptive',True,1.),('adaptive',False,2.),
                                          ('adaptive',False,3.),('unit',False,1.)]:
            scores=dict(unit=2.5, challenger=2., adaptive=adaptive)
            scores['selected']=scores[winner]
            self.assertIs(study.eligible(winner,scores),expected)
        with self.assertRaises(ValueError):
            study.eligible('adaptive',dict(unit=2.,challenger=2.,adaptive=1.,selected=2.))

    def test_closed_gate_allocates_zero_gpu_calls_and_is_replayable(self):
        with TemporaryDirectory() as directory, patch.object(study,'OUT',Path(directory)):
            study.save(study.OUT/'decision.json',dict(promote=False))
            study.closed()
            study.closed()
            data=study.read(study.OUT/'completion.json')
            self.assertEqual([data[k] for k in ('n','new_quality_images','warmups','timed_calls')],[0,0,0,0])
            (study.OUT/'ordinary').mkdir()
            with self.assertRaises(ValueError):
                study.closed()

    def test_fp32_multiply_and_bf16_cast_match_donor_after_switches(self):
        gen=torch.Generator().manual_seed(46)
        attn,ff=(torch.randn((37,32),generator=gen).bfloat16() for i in range(2))
        layers={'attention':(0,attn.clone(),attn.clone()), 'ff':(1,ff.clone(),ff.clone())}
        gain=deploy.Gains(layers)
        for high in [True, False,True,True,False]:
            gain.install(high)
            self.assertTrue(torch.equal(layers['attention'][1],attn))
            self.assertTrue(torch.equal(layers['ff'][1],(ff.float()*(1.0625 if high else 1.)).bfloat16()))
        self.assertEqual(gain.bytes,2*ff.element_size()*ff.numel())

    def test_online_timed_call_reads_condition_once_and_installs_policy_inside(self):
        x=torch.arange(9,dtype=torch.bfloat16).reshape(1,9)
        row=dict(id='id',seed=931)
        class Pipe:
            _dev_encoder_sha256='expected'
            num_timesteps=50
            def __call__(self,**kwargs):
                self.args=kwargs
                return SimpleNamespace(images=[11])
        live=deploy.Deployment.__new__(deploy.Deployment)
        live.pipe=Pipe()
        live.gains=SimpleNamespace(install=lambda high: log.append(('install',high)))
        live.model=dict(weights=[0.]*9,intercept=-1.)
        live.observer=lambda r,x,high:log.append(('observe',r['seed'],high))
        log=[]
        def reader(r,encoder):
            log.append(('read',encoder))
            return dict(pooled_prompt_embeds=x,prompt_embeds=x)
        with patch.object(deploy.flux_dev,'read_embeddings',side_effect=reader), patch.object(torch.Tensor,'to',lambda tensor,device:tensor):
            live.activate('unit')
            self.assertEqual(log,[('install',False)])
            self.assertEqual(live.image('unit',row),11)
            live.activate('adaptive')
            self.assertEqual(log,[('install',False),('read','expected')])
            self.assertEqual(live.image('adaptive',row),11)
            self.assertEqual(log[-3:],[('read','expected'),('install',True),('observe',931,True)])
            self.assertEqual(live.pipe.args['generator'].initial_seed(),931)
            self.assertEqual(live.pipe.args['num_inference_steps'],50)
            self.assertEqual(live.pipe.args['guidance_scale'],3.5)

    def test_grid_measures_only_missing_high_and_always_measures_adaptive(self):
        for donor_high in (False,True):
            with self.subTest(donor_high=donor_high), ExitStack() as stack:
                root=Path(stack.enter_context(TemporaryDirectory()))
                stack.enter_context(patch.object(study,'ROOT',root))
                stack.enter_context(patch.object(study,'rel',lambda p:str(Path(p).relative_to(root))))
                stack.enter_context(patch.object(study,'OUT',root/'confirm256'))
                stack.enter_context(patch.object(study,'old',root/'fit'))
                stack.enter_context(patch.object(study.policy,'DONOR',root/'pooled'))
                for path,value in [(study.OUT/'protocol.json',{}),(study.OUT/'decision.json',{}),
                                   (study.policy.DONOR/'completion.json',{}),
                                   (study.old/'selection.json',dict(model=dict(weights=[0.,1.],intercept=0.)))]:
                    study.save(path,value)
                rows=[dict(id=str(i),filename='r'+str(i),seed=i) for i in range(24)]
                rng=np.random.default_rng(310)
                unit,high,adaptive,ref=rng.normal(size=(4,24,7)).astype('float32')
                text=rng.normal(size=(24,2)).astype('float32')
                def controls(*args):
                    return ({'unit':unit,'challenger':high} if donor_high else {'unit':unit}),{},ref
                stack.enter_context(patch.object(study,'controls',side_effect=controls))
                stack.enter_context(patch.object(study.policy,'embedding_bank',return_value=text))
                stack.enter_context(patch.object(deploy,'Deployment',return_value=SimpleNamespace(runtime=lambda:{})))
                def measure(folder,rows,arms,run,scorer,live):
                    self.assertEqual(arms,['adaptive'] if donor_high else ['challenger','adaptive'])
                    if live:
                        for r,x in zip(rows,text):
                            live.observer(r,x,bool(x[1]<0))
                    data={'adaptive':adaptive,'reference':ref}
                    if 'challenger' in arms:
                        data['challenger']=high
                    return data,dict(feature_sha256={a:'hash' for a in data})
                stack.enter_context(patch.object(study.grid,'measure',side_effect=measure))
                settings=dict(feature_policy={},source=dict(official=dict(encoder_provenance={})))
                study.quality(settings,[],rows,verify=False)
                study.quality(settings,[],rows,verify=True)
                q=study.read(study.OUT/'quality.json')
                self.assertEqual(q['adaptive_raised'],int((text[:,1]<0).sum()))
                self.assertEqual(q['new_images'],len(rows)*(1 if donor_high else 2))
                for k,bank in [('unit',unit),('challenger',high),('adaptive',adaptive)]:
                    self.assertAlmostEqual(q['scores'][k],study.gaussian_fid(bank,ref))

    def test_portable_three_row_table_checks_donor_features_and_distinct_latency(self):
        import csv
        with TemporaryDirectory(dir=study.ROOT) as path, patch.object(study,'OUT',Path(path)):
            unit_dir=study.MANIFEST.parent
            src=study.read(unit_dir/'fid.json')
            gen=dict(path=study.rel(unit_dir/'features.npz'),sha256=src['features_sha256'])
            ref=dict(path=study.rel(study.COMMON_REFERENCE),sha256=src['ref_features_sha256'])
            q=dict(sources={a:gen for a in study.ARMS}|dict(reference=ref),
                   scores={a:src['fid'] for a in study.ARMS})
            study.save(study.OUT/'quality.json',q)
            clock=study.OUT/'timing_sessions/test/latency.json'
            times={a:float(7+i) for i,a in enumerate(study.ARMS)}
            study.save(clock,dict(samples={a:[dict(seconds=s)]*10 for a,s in times.items()}))
            t=dict(session='test',median_seconds=times,latency_sha256=study.digest(clock))
            study.deployment_table(q,t)
            with (study.OUT/'deployment_sources.csv').open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual([r['method'] for r in rows],list(study.ARMS))
            self.assertEqual([float(r['seconds']) for r in rows],list(times.values()))

    def test_reuse_prior_challenger_only_when_bound_to_exact_feature_bank(self):
        with TemporaryDirectory(dir=study.ROOT) as tmp, patch.object(study.policy,'DONOR',Path(tmp)):
            rows=[dict(id=str(i)) for i in range(16)]
            rng=np.random.default_rng(83)
            unit,high,ref=rng.normal(size=(3,16,11))
            refhash=study.digest(study.COMMON_REFERENCE)
            unitpoint=tuple(study.policy.POINTS['unit'])
            donor=study.policy.DONOR
            folder=donor/'confirm'
            settings=dict(confirm=dict(selected_rows_sha256='rows'),feature_policy={'mode':'clean'})
            prior=(dict(unit=list(unitpoint)),{unitpoint:unit},{unitpoint:dict(path='unit',sha256='a')},{},ref,refhash)
            with patch.object(study.pooled,'prior_panel',return_value=prior):
                for elevated in (False,True):
                    gains=study.policy.POINTS['challenger' if elevated else 'unit']
                    study.save(donor/'selection.json',dict(gains=gains))
                    points=dict(unit=list(unitpoint),pooled=gains)
                    selected=study.digest(donor/'selection.json')
                    study.save(folder/'execution.json',dict(selection=selected,points=points,reference=refhash,
                               ordinary=True,manifest='rows',new_quality_arms=['pooled'] if elevated else [],
                               source_confirmation=study.digest(study.policy.SOURCE/'confirmation.json')))
                    source=dict(path=study.rel(folder/'features/pooled.npz'),sha256='h')
                    done=dict(run=study.digest(folder/'execution.json'),n=16,status='measured',points=points,
                              selection=selected,reference=refhash,new_images=256 if elevated else 0,
                              sources=dict(pooled=source),scores=dict(pooled=study.gaussian_fid(high,ref)))
                    study.save(donor/'completion.json',done)
                    features=dict(reference=ref,pooled=high)
                    with patch.object(study.grid,'measure',return_value=(features,dict(feature_sha256=dict(pooled='h')))) as score:
                        controls, sources, _=study.controls(settings,[],rows)
                        self.assertEqual(set(controls),{'unit','challenger'} if elevated else {'unit'})
                        self.assertEqual(score.call_count,int(elevated))
                        if elevated:
                            self.assertEqual(source,sources['challenger'])
                            done['sources']['pooled']=dict(path=source['path'],sha256='corrupt')
                            study.save(donor/'completion.json',done)
                            with self.assertRaises(ValueError):
                                study.controls(settings,[],rows)
