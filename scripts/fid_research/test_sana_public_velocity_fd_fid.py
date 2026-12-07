"""Verify matched Fréchet/LS selection, frozen decisions, fresh static generation and the measurement clock on CPU."""
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import sana_public_velocity_fd_fid as q


def pipeline():
    base=torch.nn.Linear(2,2).bfloat16().eval()
    with torch.no_grad():
        base.weight.copy_(torch.eye(2))
        base.bias.zero_()
    heads={a:{k:v.clone()*(i+1) for k,v in base.state_dict().items()} for i,a in enumerate(q.ARMS)}
    pipe=SimpleNamespace(transformer=torch.nn.Module())
    pipe.transformer.proj_out=base
    return pipe,heads


class StaticFD(unittest.TestCase):
    def setUp(self):
        self.stack=ExitStack()
        self.addCleanup(self.stack.close)
        self.root=Path(self.stack.enter_context(TemporaryDirectory()))
        self.stack.enter_context(patch.object(q,'ROOT',self.root))
        self.stack.enter_context(patch.object(q,'OUT',self.root/'moment'))
        self.stack.enter_context(patch.object(q.donor,'OUT',self.root/'ls'))
        self.row=dict(id='id',seed=99,filename='name',category='a')
        self.pipe,self.heads=pipeline()

    def test_quality_observes_calls_and_timing_keeps_plain_linear(self):
        d=q.StaticHeads(self.heads,self.pipe)
        original=d.layers['stock']
        def generator(pipe,model,r,res,n):
            self.assertEqual((model,r,res,n),('sana',self.row,1024,20))
            for _ in range(20):
                out=pipe.transformer.proj_out(torch.ones(2,dtype=torch.bfloat16))
            return Image.new('RGB',(1024,1024),int(out[0]))
        with patch.object(q.study,'generate_one',side_effect=generator):
            with q.quality_trace(d,self.root,'run') as traced:
                for i,a in enumerate(q.ARMS):
                    traced.activate(a)
                    self.assertIs(type(self.pipe.transformer.proj_out),torch.nn.Linear)
                    im=traced.image(a,self.row)
                    self.assertEqual(im.getpixel((1,1)),(i+1,0,0))
                    path=self.root/'images'/a/'name.png'
                    path.parent.mkdir(parents=True)
                    im.save(path)
            self.assertEqual(q.call_evidence(self.root,[self.row],q.ARMS,'run')['count'],3)
            for layer in d.layers.values():
                self.assertFalse(layer._forward_hooks)
            d.activate('moment')
            self.assertEqual(d.image('moment',self.row).getpixel((1,1)),(3,0,0))
        d.activate('stock')
        self.assertIs(self.pipe.transformer.proj_out,original)
        d.validate()
        with torch.no_grad():
            d.layers['moment'].bias.fill_(2.)
        with self.assertRaisesRegex(ValueError,'Resident static'):
            d.validate()
        (self.root/'images/stock/name.png').write_bytes((self.root/'images/moment/name.png').read_bytes())
        with self.assertRaisesRegex(ValueError,'PNG'):
            q.call_evidence(self.root,[self.row],q.ARMS,'run')

    def test_mean_of_two_fids_and_primary_interval(self):
        real=np.random.default_rng(184).normal(size=(40,3))
        v=np.array([1.,0.,0.])
        banks={p:dict(reference=real,stock=real+v,static=real+s*v,moment=real+.6*v) for p,s in zip(q.PASSES,[0,1.3])}
        stats=q.statistics(banks,np.arange(40)%10)
        self.assertEqual(stats['selected'],'moment')
        self.assertAlmostEqual(stats['fids']['mean']['static'],(1.3**2)/2)
        self.assertAlmostEqual(stats['contrasts']['mean/moment_minus_static']['value'],.36-.845)
        for b in banks.values():
            b.update(moment=b['static'],stock=b['static'])
        self.assertEqual(q.statistics(banks,np.arange(40)%10)['selected'],'stock')
        banks[q.PASSES[0]]['reference']=real[::-1]
        with self.assertRaisesRegex(ValueError,'reference'):
            q.statistics(banks,np.arange(40)%10)

    def test_no_holdout_until_both_decisions_frozen(self):
        self.assertRaisesRegex(ValueError,'sibling schedule',q.bind_selections,verify=False)
        q.freeze(q.OUT/'protocol.json',dict(physical={'moment':'h'}))
        head=q.fd.ls.save_exact(q.OUT/'selected_head.safetensors',self.heads['moment'])
        q.freeze(q.OUT/'selection.json',dict(protocol=q.digest(q.OUT/'protocol.json'),selected_head_sha256=head,physical='h',selected='moment'))
        q.freeze(q.donor.OUT/'selection.json',{'selected':'static'})
        with patch.object(q,'sibling_decision',return_value={'selected':'static'}):
            (q.donor.OUT/'confirm').mkdir()
            with self.assertRaisesRegex(ValueError,'before either holdout'):
                q.bind_selections(verify=False)
            (q.donor.OUT/'confirm').rmdir()
            sha=q.bind_selections(verify=False)
            (q.donor.OUT/'confirm').mkdir()
            self.assertEqual(q.bind_selections(verify=True),sha)
            (q.donor.OUT/'selection.json').write_text('{"selected":"late"}')
            with self.assertRaisesRegex(ValueError,'Changed binding'):
                q.bind_selections(verify=True)

    def test_select_replays_matched_donors_rejects_shared_process_and_freezes_checkpoint(self):
        rng=np.random.default_rng(183)
        rows=[dict(id=str(i),seed=i,category='a') for i in range(40)]
        real=rng.normal(size=(40,3)).astype(np.float32)
        physical={a:'id-'+a for a in q.ARMS}
        spec=dict(physical=physical,words={a:q.donor.word_ids(h) for a,h in self.heads.items()})
        q.freeze(q.OUT/'protocol.json',spec)
        q.freeze(q.donor.OUT/'protocol.json',{})
        pids=[91,92]
        sibling={'fids':{}}
        old,fresh={},{}
        for i,p in enumerate(q.PASSES):
            inf={'reference':real,'stock':real+1.,'static':real+.5,'late':real+.2}
            new={'reference':real,'moment':real+(.25 if i==0 else .35)}
            def scores(b):
                return {a:q.study.fid_terms(x,real) for a,x in b.items() if a!='reference'}
            rep={'ordinary':{'scores':scores(inf)},'run':'donor/'+p,'calls':{'processes':[['boot',80+i,1]]}}
            sibling['fids'][p]={a:v['fid'] for a,v in rep['ordinary']['scores'].items()}
            old[p]=(inf,rep)
            folder=q.OUT/p/'attempts'/'f'/p
            report={'ordinary':{'scores':scores(new)},'run':'fresh/'+p,'embeddings':'same','process':['boot',pids[i],1],
                    'folder':str(folder.relative_to(self.root))}
            fresh[p]=(new,report)
            q.freeze(q.donor.OUT/p/'execution.json',dict(embeddings_sha256='same'))
            q.freeze(q.donor.OUT/p/'completion.json',rep)
            q.freeze(q.OUT/p/'completion.json',report)
            for a in q.ARMS:
                where=folder if a=='moment' else q.donor.OUT/p
                cache=where/'features'/(a+'.npz')
                cache.parent.mkdir(parents=True,exist_ok=True)
                np.savez(cache,ids=[r['id'] for r in rows],features=(new if a=='moment' else inf)[a],
                         provenance=json.dumps({'image_hashes':[p+a]*40}))
        with patch.object(q,'sibling_decision',return_value=sibling),patch.object(q.donor,'measure_stage',side_effect=lambda p,*a,**kw:old[p]),\
             patch.object(q,'measure',side_effect=lambda p,*a,**kw:fresh[p]):
            fresh[q.PASSES[1]][1]['process']=['boot',91,1]
            with self.assertRaisesRegex(ValueError,'share a generator process'):
                q.choose(rows,self.heads,spec,verify=False)
            fresh[q.PASSES[1]][1]['process']=['boot',92,1]
            result=q.choose(rows,self.heads,spec,verify=False)
            self.assertEqual(result['selected'],'moment')
            self.assertEqual(q.donor.word_ids(q.load_file(q.OUT/'selected_head.safetensors')),spec['words']['moment'])
            self.assertEqual(result['matched_repeats']['moment']['identical_pngs'],0)
            self.assertEqual(q.choose(rows,self.heads,spec,verify=True),result)
            fresh[q.PASSES[1]][1]['embeddings']='mismatch'
            with self.assertRaisesRegex(ValueError,'embeddings'):
                q.choose(rows,self.heads,spec,verify=True)

    def test_confirmation_keeps_three_arms_and_registered_primary_even_when_stock_selected(self):
        real=np.random.default_rng(91).normal(size=(40,3))
        rows=[dict(id=str(i),category='a') for i in range(len(real))]
        banks=dict(reference=real,stock=real+.4,static=real+.5,moment=real+.75)
        scores={a:q.study.fid_terms(banks[a],real) for a in q.ARMS}
        report=dict(process=['holdout',2,2],timing=dict(seconds=dict(stock=1.,static=1.1,moment=1.15)),ordinary=dict(scores=scores,feature_sha256='f'))
        spec=dict(physical={a:'phys/'+a for a in q.ARMS},words={a:q.donor.word_ids(h) for a,h in self.heads.items()})
        q.freeze(q.OUT/'protocol.json',spec)
        q.freeze(q.OUT/'selection.json',dict(selected='stock',processes={'a':[['search',1,1]]}))
        q.fd.ls.save_exact(q.OUT/'selected_head.safetensors',self.heads['stock'])
        q.freeze(q.OUT/'confirm/completion.json',report)
        with patch.object(q,'register',return_value=(rows,rows,self.heads,spec)),patch.object(q,'bind_selections',return_value='dual'),\
             patch.object(q,'measure',return_value=(banks,report)) as measured:
            q.execute('confirm')
            self.assertEqual(measured.call_args.args[0],'confirm')
            self.assertEqual(measured.call_args.kwargs['gate'],'dual')
            res=q.read(q.OUT/'confirmation.json')
            self.assertEqual(res['primary'],'moment_minus_static')
            self.assertAlmostEqual(res['contrasts'][res['primary']]['value'],3*(.75**2-.5**2))
            self.assertEqual(res['selected_minus_stock']['value'],0.)
            self.assertEqual(len(res['fids']),3)
            self.assertEqual(q.read(q.OUT/'completion.json')['new_confirmation_images'],3*len(rows))

    def test_single_process_attempt_quality_restores_three_plain_heads_before_benchmark_and_cpu_replay(self):
        rows=[dict(id=str(i),filename=str(i),category='fixture',seed=i) for i in range(400)]
        spec=dict(panels={'confirm':dict(n=400,ordered_rows_sha256=q.objhash(rows))},physical={a:'p'+a for a in q.ARMS},
                  scorer={'device':'cuda'})
        q.freeze(q.OUT/'protocol.json',spec)
        runs=[]
        def ordinary(folder,cohort,arms,run,scorer,deployment=None):
            self.assertEqual((len(cohort),arms,scorer),(400,q.ARMS,spec['scorer']))
            self.assertEqual(q.read(folder/'execution.json')['gate'],'both')
            if deployment is not None:
                for a in arms:
                    deployment.activate(a)
                    deployment.image(a,cohort[0])
            order=q.donor.orders(cohort,arms,'masked-kv/confirm')
            return {},dict(order_sha256=q.objhash(order))
        def bench(folder,deployment,cohort,arms,run):
            if deployment is not None:
                for a in arms:
                    deployment.activate(a)
                    self.assertFalse(deployment.pipe.transformer.proj_out._forward_hooks)
                    self.assertIs(deployment.pipe.transformer.proj_out,deployment.layers[a])
                    deployment.image(a,cohort[0])
                q.freeze(folder/'latency.json',{'run':run})
            return {a:float(i+1) for i,a in enumerate(arms)}
        def generate(pipe,model,r,size,steps):
            for _ in range(steps):
                pipe.transformer.proj_out(torch.ones(2,dtype=torch.bfloat16))
            return Image.new('RGB',(2,2))
        original_constructor=q.StaticHeads
        with patch.object(q.donor,'exclusive'),patch.object(torch.cuda,'get_device_capability',return_value=(12,0)),\
             patch.object(torch.cuda,'get_device_name',return_value='RTX 5090'),patch.object(q.donor.panels,'embeddings',return_value='emb'),\
             patch.object(q,'StaticHeads',side_effect=lambda heads:original_constructor(heads,self.pipe)) as ctor,patch.object(q.study,'measure',side_effect=ordinary),\
             patch.object(q.study,'benchmark',side_effect=bench),patch.object(q.study,'generate_one',side_effect=generate),\
             patch.object(q,'call_evidence',return_value={'count':1200}):
            for replay in (False,True):
                banks,proof=q.measure('confirm',rows,self.heads,spec,replay=replay,gate='both')
                runs.append(proof)
            self.assertEqual(ctor.call_count,1)
        self.assertEqual(runs[0],runs[1])
        self.assertEqual(runs[0]['observed']['count'],1200)
        clock=self.root/runs[0]['timing']['clock']
        self.assertEqual(q.digest(clock),runs[0]['timing']['sha256'])
