"""Exercise SANA ordinary scheduling, independent repeat-FID selection, and capture-to-pixel receipts."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import sana_public_velocity_fid as q


def fixture():
    base=torch.nn.Linear(2,2).bfloat16().eval()
    with torch.no_grad():
        base.weight.copy_(torch.eye(2))
        base.bias.zero_()
    stock={k:v.clone() for k,v in base.state_dict().items()}
    diagonal={k:v*2 for k,v in stock.items()}
    pipe=SimpleNamespace(transformer=torch.nn.Module())
    pipe.transformer.proj_out=base
    return pipe,{'stock':stock,'diagonal':diagonal}


class VelocityFIDTests(unittest.TestCase):
    def test_real_linear_switches_on_ninth_call_and_resets(self):
        pipe,heads=fixture()
        original=pipe.transformer.proj_out
        d=q.Deployment(heads,pipe=pipe)
        row={'id':'x','filename':'x','seed':4}
        actual=[]
        def generate(pipe,model,this,res,n):
            self.assertEqual((model,this,res,n),('sana',row,1024,20))
            vals=[pipe.transformer.proj_out(torch.ones(2,dtype=torch.bfloat16)).tolist() for _ in range(n)]
            actual.append(vals)
            return Image.new('RGB',(1024,1024))
        with patch.object(q.study,'generate_one',side_effect=generate):
            for a in ['stock','late','late','static','stock']:
                d.activate(a)
                self.assertIs(type(pipe.transformer.proj_out), q.LateHead if a=='late' else torch.nn.Linear)
                d.image(a,row)
                self.assertEqual(actual[-1],[[float(1+(x=='diagonal'))]*2 for x in q.SCHEDULE[a]])
        with patch.object(q.study,'generate_one',side_effect=lambda *args:None):
            d.activate('late')
            with self.assertRaisesRegex(ValueError,'20-step'):
                d.image('late',row)
        d.restore()
        self.assertIs(pipe.transformer.proj_out,original)
        self.assertFalse(original._forward_hooks)
        self.assertEqual(q.word_ids(original.state_dict()),q.word_ids(heads['stock']))

    def test_objective_requires_both_complete_draws_and_exact_ties(self):
        first=dict(stock=10.,static=7.,late=10.)
        second=dict(stock=10.,static=14.,late=9.)
        winner,means=q.select(dict(zip(q.PASSES,[first,second])))
        self.assertEqual(winner,'late')
        self.assertEqual(means,dict(stock=10.,static=10.5,late=9.5))
        same={a:2. for a in q.ARMS}
        self.assertEqual(q.select(dict(zip(q.PASSES,[same,same])))[0],'stock')
        for bad in (np.nan,np.inf,-np.inf):
            with self.assertRaisesRegex(ValueError,'Nonfinite'):
                q.select(dict(zip(q.PASSES,[same,same|{'late':bad}])))
        with self.assertRaisesRegex(ValueError,'complete'):
            q.select({q.PASSES[0]:same})

    def test_two_fids_averaged_without_pooling_prompt_replicates(self):
        real=np.random.default_rng(32).normal(size=(40,4))
        axis=np.eye(4)[0]
        banks={q.PASSES[0]:{'reference':real,'stock':real+axis,'static':real,'late':real+.8*axis},
               q.PASSES[1]:{'reference':real.copy(),'stock':real+axis,'static':real+1.6*axis,'late':real+.8*axis}}
        result=q.search_statistics(banks,np.arange(40)%10)
        self.assertEqual(result['selected'],'late')
        self.assertAlmostEqual(result['fids']['mean']['static'],1.28)
        self.assertAlmostEqual(result['fids']['mean']['late'],.64)
        key='mean/late-minus-stock'
        self.assertAlmostEqual(result['contrast'][key]['value'],-.36)
        self.assertEqual(len(result['contrast'][key]['deleted']),10)
        self.assertTrue(np.allclose(result['contrast'][key]['deleted'],-.36))
        banks[q.PASSES[1]]['reference']=real[::-1]
        with self.assertRaisesRegex(ValueError,'reference'):
            q.search_statistics(banks,np.arange(40)%10)

    def test_freeze_selection_rejects_same_process_and_changed_recorded_winner(self):
        with TemporaryDirectory() as temp, patch.object(q,'OUT',Path(temp)):
            root=q.OUT
            for stage in q.PASSES:
                q.freeze(root/stage/'completion.json',{'fixture':stage})
            q.freeze(root/'protocol.json',{'fixture':'protocol'})
            rows=[{'id':str(i),'category':'fixture'} for i in range(40)]
            real=np.random.default_rng(2028).normal(size=(40,4))
            heads=fixture()[1]
            signatures={a:q.word_ids(h) for a,h in heads.items()}
            spec=dict(physical={a:'deployment/'+a for a in q.ARMS},weights=signatures)
            processes=[['boot',1,123],['boot',1,123]]
            def replay(stage,rows,arms,heads,spec,**flags):
                k=q.PASSES.index(stage)
                banks={'reference':real,'stock':real+1.,'static':real+.5,'late':real+(.25 if k==0 else .2)}
                scores={a:q.study.fid_terms(banks[a],real) for a in arms}
                return banks,{'calls':{'processes':[processes[k]]},'ordinary':{'scores':scores}}
            with patch.object(q,'measure_stage',side_effect=replay):
                with self.assertRaisesRegex(ValueError,'same generator process'):
                    q.choose(rows,heads,spec,verify=False)
                processes[1]=['boot',1,124]
                result=q.choose(rows,heads,spec,verify=False)
                self.assertEqual(result['selected'],'late')
                self.assertEqual(result['schedule'],q.SCHEDULE['late'])
                self.assertEqual(result,q.choose(rows,heads,spec,verify=True))
                (root/'selection.json').write_text(json.dumps(result|{'selected':'static'}))
                with self.assertRaisesRegex(ValueError,'disagree'):
                    q.choose(rows,heads,spec,verify=True)

    def test_session_receipt_contains_executed_scheduling_order_and_physical_pixels(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            pipe,heads=fixture()
            d=q.Deployment(heads,pipe=pipe)
            traced=q.Traced(d,folder,'hashed-run')
            row={'id':'r','seed':13,'filename':'r'}
            def generate(pipe,model,this,res,n):
                for _ in range(n):
                    pipe.transformer.proj_out(torch.ones(2,dtype=torch.bfloat16))
                return Image.new('RGB',(1024,1024),(32,12,64))
            with patch.object(q.study,'generate_one',side_effect=generate):
                traced.activate('late')
                im=traced.image('late',row)
            target=folder/'images/late/r.png'
            target.parent.mkdir(parents=True)
            im.save(target)
            spec={'weights':d.words}
            proof=q.call_audit(folder,[row],['late'],'hashed-run',spec)
            self.assertEqual(proof['processes'],[q.process_id()])
            self.assertEqual(proof['unique_images'],1)
            path=traced.path/'late/r.json'
            receipt=json.loads(path.read_text())
            changed=receipt|{'heads':['diagonal']*20}
            path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError,'schedule'):
                q.call_audit(folder,[row],['late'],'hashed-run',spec)
            path.write_text(json.dumps(receipt))
            Image.new('RGB',(1024,1024)).save(target)
            with self.assertRaisesRegex(ValueError,'PNG'):
                q.call_audit(folder,[row],['late'],'hashed-run',spec)
            d.restore()


if __name__=='__main__':
    unittest.main()
