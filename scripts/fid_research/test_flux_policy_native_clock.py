from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import flux_policy_native_clock as clock


class PolicyClockTests(unittest.TestCase):
    def test_gate_strict_against_three_registered_baselines(self):
        scores=dict(rb=12.,unit=13.,challenger=14.,t5=15.,clip=10.,official=11.)
        r=dict(eligible=True,scored_rows=2000,new_generated_images=0,measured_latency=None,
               statistics=dict(scores=scores),timing_eligible=True)
        self.assertTrue(clock.gate_value(r))
        for name in ('t5','unit','challenger'):
            tied=dict(r,statistics=dict(scores=dict(scores,**{name:12.})))
            with self.assertRaisesRegex(ValueError,'gate'):
                clock.gate_value(tied)
            self.assertFalse(clock.gate_value(dict(tied,timing_eligible=False)))
        with self.assertRaisesRegex(ValueError,'Incomplete'):
            clock.gate_value(dict(r,scored_rows=256))

    def test_probes_capture_first_occurrence_of_joint_routes(self):
        self.assertEqual(clock.chosen_probes([False,True,True,False,True],[False,False,True,True,False]),[0,1,2,3])
        self.assertEqual(clock.chosen_probes([True]*3,[False]*3),[0])
        with self.assertRaises(ValueError):
            clock.chosen_probes([1],[True])

    def test_real_native_route_logic_and_physical_endpoint_with_cpu_pipeline(self):
        live=clock.Deployment.__new__(clock.Deployment)
        word=torch.tensor([8.],dtype=torch.bfloat16)
        live.gains=clock.native.gain.Gains({'ff':(1,word,word.clone())})
        live.arm=live.last_route=live.trace=None
        live.routes=[]
        live.capture_condition=True
        live.encoder='encoder'
        w=np.zeros(4096)
        w[0]=1.
        model=dict(weights=w.tolist(),intercept=-.25)
        live.cost_models={arm:clock.online_cost_model(model,arm) for arm in clock.POLICIES}
        class Pipe:
            num_timesteps=4
            def __call__(self,**args):
                self.seed=args['generator'].initial_seed()
                self.used=(args['prompt_embeds'].shape,args['num_inference_steps'],args['guidance_scale'])
                return SimpleNamespace(images=[Image.new('RGB',(1024,1024))])
        live.pipe=Pipe()
        def cpu_only(t,*a,**kw):
            if a==('cuda',):
                return t
            return orig_to(t,*a,**kw)
        orig_to=torch.Tensor.to
        row=dict(id='one',seed=7)
        for val,rb,t5 in [(1.,True,False),(-1.,False,True),(.25,False,False)]:
            text=torch.zeros((1,256,4096),dtype=torch.bfloat16)
            text[:,:,0]=val
            cached=dict(prompt_embeds=text,pooled_prompt_embeds=torch.zeros((1,768),dtype=torch.bfloat16))
            with patch.object(clock.ctx,'read_text',return_value=cached) as loader,patch.object(torch.Tensor,'to',cpu_only):
                for arm,high in [('rb',rb),('t5',t5)]:
                    live.activate('unit' if high else 'challenger')
                    live.activate(arm)
                    live.image(arm,row)
                    event=live.routes[-1]
                    cost=(val-.25)*(-1 if arm=='rb' else 1)
                    expect={'one':dict(seed=7,t5_bf16_sha256=clock.ctx.array_hash(text[0].view(torch.uint16).numpy()),
                                       **{arm:dict(high=high,cost=cost)})}
                    clock.route_check(event,row,arm,expect,smoke=True)
                    self.assertEqual(word.item(),8.5 if high else 8.)
                    self.assertEqual(live.pipe.seed,7)
                    self.assertEqual(live.pipe.used,(text.shape,4,0.))
                    with self.assertRaises(ValueError):
                        clock.route_check(dict(event,seed=8),row,arm,expect,smoke=True)
                self.assertEqual(loader.call_count,2)

    def test_gate_closed_runs_no_native_session_or_clock_and_checks_conflicting_artifacts(self):
        with TemporaryDirectory() as tmp,patch.object(clock,'OUT',Path(tmp)),patch.object(clock,'RESULT',Path(tmp)/'quality.json'):
            for name in ('gate.json','protocol.json','quality.json'):
                (Path(tmp)/name).write_text('{}')
            with patch.object(clock,'register',return_value=({},None,None,None,None)),\
                 patch.object(clock,'gate',return_value=False),patch.object(clock.quality.prior,'rel',side_effect=lambda p:p.name),\
                 patch.object(clock,'measured') as measured:
                clock.run('gate')
                receipt=clock.read(Path(tmp)/'completion.json')
                self.assertEqual(receipt['status'],'not_advanced')
                self.assertEqual(receipt['timed_calls'],0)
                self.assertIsNone(receipt['new_fid'])
                clock.run('verify')
                self.assertTrue((Path(tmp)/'verified.sha256').is_file())
                measured.assert_not_called()
                (Path(tmp)/'sessions').mkdir()
                with self.assertRaisesRegex(ValueError,'Closed'):
                    clock.run('time')


    def test_cpu_verifier_rejects_missing_timed_route_even_with_updated_file_receipt(self):
        import json
        rows=[dict(id='p'+str(i),filename=str(i),seed=i,category='same') for i in range(13)]
        order=clock.native.clock.timing_order(rows,clock.ARMS)
        plan=dict(clock_order=order,probe_indices=[],clock_ids=[r['id'] for r in rows],
                  conditions={r['id']:dict(seed=r['seed'],rb=dict(high=True,cost=-.2),t5=dict(high=False,cost=.1)) for r in rows})
        with TemporaryDirectory() as tmp,patch.object(clock,'OUT',Path(tmp)),patch.object(clock,'RESULT',Path(tmp)/'quality.json'):
            root=Path(tmp)
            for name in ['protocol.json','gate.json','quality.json']:
                (root/name).write_text('{}')
            sess='boot-123-456'
            trial=root/'sessions'/sess
            trial.mkdir(parents=True)
            def put(name,record):
                (trial/(name+'.json')).write_text(json.dumps(record))
            put('execution',dict(session=sess,protocol=clock.digest(root/'protocol.json'),gate=clock.digest(root/'gate.json')))
            put('probes',[])
            raw=dict(run=clock.digest(trial/'execution.json'),warmup=3,timed=10,order=order,
                     samples={a:[dict(id=r['id'],seed=r['seed'],seconds=1.) for r in rows[3:]] for a in clock.ARMS},
                     median_seconds={a:1. for a in clock.ARMS})
            put('latency',raw)
            events=[dict(id=r['id'],seed=r['seed'],arm=a,challenger=plan['conditions'][r['id']][a]['high'],
                         cost=plan['conditions'][r['id']][a]['cost']) for r in rows for a in order[r['id']] if a in clock.POLICIES]
            put('routes',events)
            put('runtime',dict(capability=[12,0],gpu='RTX 5090',process=123,ff_endpoint_bytes=128))
            receipt=dict(status='measured',session=sess,files={k:clock.digest(trial/(k+'.json')) for k in
                         ('execution','probes','latency','routes','runtime')},protocol=clock.digest(root/'protocol.json'),
                         gate=clock.digest(root/'gate.json'),reused_fid2000=clock.digest(clock.RESULT),new_fid=None,
                         fresh_probe_calls=0,warmup_calls=12,timed_calls=40)
            self.assertEqual(clock.check_session(receipt,plan,rows),{a:1. for a in clock.ARMS})
            put('routes',events[:-1])
            receipt['files']['routes']=clock.digest(trial/'routes.json')
            with self.assertRaises(ValueError):
                clock.check_session(receipt,plan,rows)


if __name__=='__main__':
    unittest.main()
