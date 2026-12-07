"""CPU verification of the native eight-step FID comparison and its frozen eligibility rule."""
from collections import Counter
from contextlib import ExitStack
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.stats import spearmanr
import torch

import flux_dev_step8_fidelity as study
from test_flux_dev_final5000 import FixtureCampaign
from flux_terminal_native import _tensor_hash


class FidelityTests(unittest.TestCase):
    def test_spearman_and_shortlist_match_exhaustive_five_arm_orderings(self):
        cheap=np.arange(5)
        for g in permutations(range(5)):
            r=study.compare(cheap,g)
            rho=spearmanr(cheap,g).statistic
            self.assertAlmostEqual(r['spearman'],rho)
            self.assertEqual(r['qualifies'],(rho>=.5-1e-12) and np.argmin(g)<2)
        tie=study.compare([2,1,1,1,3],[0,0,2,3,4])
        self.assertEqual(tie['cheap_top_two'],study.NAMES[1:3])
        self.assertEqual(tie['gold_winner'],'center')
        self.assertFalse(tie['gold_in_cheap_top_two'])
        flat=study.compare([1.]*5,[1,2,3,4,5])
        self.assertIsNone(flat['spearman'])
        self.assertFalse(flat['qualifies'])
        self.assertEqual(flat['delta50']['ffn_plus'],4)

    def test_cpu_native_installer_distinguishes_wrong_family_bytes(self):
        exp=object.__new__(study.Campaign)
        exp.layers={n:(k,torch.zeros(2,3,dtype=torch.bfloat16),torch.ones(2,3,dtype=torch.bfloat16)) for k,n in enumerate(('attn','ffn'))}
        hashes={n:_tensor_hash(v[2]*study.POINTS[1][v[0]]) for n,v in exp.layers.items()}
        study.install(exp,'attention_minus',study.source.hash_rows(hashes))
        with self.assertRaisesRegex(ValueError,'Installed physical'):
            study.install(exp,'ffn_minus',study.source.hash_rows(hashes))

    def test_both_same_folds_must_pass_regardless_of_full128_or_sensitivity(self):
        rows=[dict(category='ca' if i%2 else 'cb') for i in range(12)]
        real=np.zeros((len(rows),3))
        gold={a:np.full_like(real,i) for i,a in enumerate(study.NAMES)}
        cheap={a:bank.copy() for a,bank in gold.items()}
        halves=[list(range(6)),list(range(6,12))]
        for i,a in enumerate(study.NAMES):
            cheap[a][6:]=4-i
        r=study.evaluate(cheap,gold,real,rows,dict(fold_indices=halves))
        self.assertFalse(r['screen_qualified'])
        self.assertEqual([f['qualifies'] for f in r['folds']],[True,False])
        self.assertEqual(r['folds'][0]['spearman'],1)
        self.assertEqual(set(r['sensitivity']['leave_one_category_out']),{'ca','cb'})

    def test_resumed_quality_true_step_calls_paired_clock_and_cpu_replay(self):
        with TemporaryDirectory() as tmp,ExitStack() as stack:
            base=Path(tmp)
            origin=base/'historical'
            out=base/'screen'
            study.save(origin/'design.json',{})
            device=dict(gpu='fixture RTX 5090',capability=[12,0],torch_cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version())
            study.save(origin/'device.json',device)
            study.save(origin/'official/group_map.json',{})
            for name in ('protocol','implementation'):
                study.save(out/(name+'.json'),{})
            rows=[dict(id=f'fixture_{i}',seed=i,prompt=str(i),filename=str(i),category=str(i%2)) for i in range(16)]
            real=np.zeros((len(rows),2048),dtype=np.float32)
            real[:,0]=np.arange(len(rows))/255.
            gold={a:real+(j-1)*.001 for j,a in enumerate(study.NAMES)}
            study_config=dict(source={},generator_tf32=dict(cudnn=True,matmul=False))
            spec=dict(scorer={'blas_thread_environment':{}},model_conditions={'batch_size':1},source={},real_sha256='real',
                      ordered_embeddings_sha256='embedding',ordered_rows_sha256='rows',fold_indices=[list(range(8)),list(range(8,16))],
                      history_50={a:dict(files={'features.npz':'fixture'},generator_seconds=1.) for a in study.NAMES})
            impl=dict(protocol_sha256=study.digest(out/'protocol.json'),physical={a:a+' packed' for a in study.NAMES})
            calls=Counter()
            starts=[]
            fail=[('attention_minus',3)]
            check=type(self).assertEqual
            class Fake:
                def __init__(obj,args,design,source,control):
                    starts.append(args.model)
                    obj.design=design
                    obj.evaluator=object.__new__(FixtureCampaign)
                    study.save(out/'official/group_map.json',{})
                    check(self,control,'official')
                def image(obj,row):
                    s=obj.design['steps']
                    if fail==[(obj.arm,row['seed'])]:
                        raise RuntimeError('interrupted')
                    calls[s,obj.arm,row['seed']]+=1
                    return Image.new('RGB',(1024,1024),(row['seed']+study.NAMES.index(obj.arm),0,0))
            for obj,key,value in [(study,'OUT',out),(study,'ORIGIN',origin),(study,'Campaign',Fake),(study,'exclusive',lambda:None),
                    (study,'panel',lambda:(rows,study_config,gold,real,spec)),(study,'bind',lambda _:impl),
                    (study,'install',lambda obj,arm,h:setattr(obj,'arm',arm)),(torch.cuda,'get_device_capability',lambda:(12,0)),
                    (torch.cuda,'get_device_name',lambda:device['gpu']),(torch.cuda,'synchronize',lambda:None)]:
                stack.enter_context(patch.object(obj,key,value))
            with self.assertRaisesRegex(RuntimeError,'interrupted'):
                study.execute('run')
            fail.clear()
            study.execute('run')
            self.assertEqual(starts,['dev','dev'])
            r=study.read(out/'result.json')
            self.assertEqual(sum(calls.values()),len(rows)*5+26)
            self.assertEqual(Counter({k:sum(v for (s,_,_),v in calls.items() if s==k) for k in (8,50)}),{8:len(rows)*5+13,50:13})
            self.assertEqual(r['cost']['new_completed_denoiser_calls'],len(rows)*5*8+13*58)
            self.assertEqual(len(r['cost']['unresolved_attempts']),1)
            c=calls.copy()
            study.execute('verify')
            self.assertEqual(c,calls)
            latency=study.read(out/'latency.json')
            self.assertEqual([x['id'] for x in latency['samples']['step8']],[r['id'] for r in rows[3:13]])
            self.assertEqual(len(latency['order']),13)
            (out/'quality/ffn_plus/images/2.png').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'checksum'):
                study.execute('verify')


if __name__=='__main__':
    unittest.main()
