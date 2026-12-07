"""CPU checks of ordinary four-state routing, paired arithmetic, and publication after measurement."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import pixart_gptq_transfer400 as study


class TransferTest(unittest.TestCase):
    def test_live_proof_rejects_switching_only_up_or_using_wrong_kv(self):
        kv=sorted(study.grid.KV)
        native={'layer1':{},'layer2':{}}
        raw={r:{'path':r} for r in study.ROLES}
        state=dict(states=raw,changed_residual_layers=['layer1'])
        proofs={}
        for a in study.ROLES:
            proof=dict(state=raw[a],qweight_sha256=dict(layer1=str(a in study.NEW),layer2='common'),
                       up_hashes={n:str(a in ('full','gptq_full')) for n in kv},gpu='RTX 5090',
                       capability=[12,0],installed_native=2)
            proofs[a]=proof
        binding=dict(expected_packed_kv={a:study.objhash(p['up_hashes']) for a,p in proofs.items()})
        study.check_device(proofs,native,state,binding)
        proofs['gptq_full']['qweight_sha256']['layer1']=proofs['full']['qweight_sha256']['layer1']
        with self.assertRaises(ValueError):
            study.check_device(proofs,native,state,binding)
        proofs['gptq_full']['qweight_sha256']['layer1']=proofs['gptq']['qweight_sha256']['layer1']
        proofs['gptq_full']['up_hashes']=proofs['gptq']['up_hashes']
        with self.assertRaises(ValueError):
            study.check_device(proofs,native,state,binding)

    def test_real_four_checkpoints_and_registered_parent_banks(self):
        src=study.read(study.OUT/'implementation.json')
        weights=study.read(study.OUT/'weights.json')
        saved=study.read(study.OUT/'state_binding.json')
        self.assertEqual(src['protocol_sha256'],study.PROTOCOL)
        self.assertEqual(saved['implementation_sha256'],study.digest(study.OUT/'implementation.json'))
        self.assertEqual(saved['weights_sha256'],study.digest(study.OUT/'weights.json'))
        self.assertEqual(len({e['state_fingerprint'] for e in weights['states'].values()}),4)
        self.assertEqual(src['expected_packed_kv']['svd'],src['expected_packed_kv']['gptq'])
        self.assertEqual(src['expected_packed_kv']['full'],src['expected_packed_kv']['gptq_full'])
        self.assertNotEqual(src['expected_packed_kv']['full'],src['expected_packed_kv']['gptq'])
        for r,p in src['donor_features'].items():
            self.assertEqual(study.digest(study.ROOT/p['path']),p['sha256'])
        self.assertAlmostEqual(src['donor_scores']['svd']['fid'],102.2788,places=4)
        self.assertAlmostEqual(src['donor_scores']['full']['fid'],100.9434,places=4)

    def test_measured_only_publication_and_full_replay_with_cpu_standins(self):
        protocol=study.read(study.OUT/'protocol.json')
        with TemporaryDirectory() as tmp,ExitStack() as stack:
            out=Path(tmp)
            stack.enter_context(patch.object(study,'OUT',out))
            rows=[dict(id=str(i),seed=i,category=str(i%10)) for i in range(400)]
            groups=study.joint.groups(rows)
            real=np.random.default_rng(47).normal(size=(400,3))
            banks={a:real+s for a,s in zip(study.ROLES,[1,2,3,5],strict=True)}
            scores={a:study.joint.fid_terms(x,real) for a,x in banks.items()}
            quality=[]
            timing=[]
            native={'a':{}}
            st={r:dict(path=r,state_fingerprint=r) for r in study.ROLES}
            signatures={r:dict.fromkeys(study.grid.KV,'full' if 'full' in r else 'base') for r in study.ROLES}
            state=dict(states=st,changed_residual_layers=['a'],weights_sha256='weights')
            binding=dict(settings={},scorer={},embeddings_sha256='emb',row_seed_sha256='seed',
                         order_sha256='order',timing_order_sha256=study.objhash(study.grid.timing_order(rows,list(study.ROLES))),
                         expected_packed_kv={a:study.objhash(v) for a,v in signatures.items()},
                         donor_scores={a:scores[a] for a in study.ROLES[:2]},donor_features={},donor_reference={},group_sha256='groups')
            stack.enter_context(patch.object(study,'source',return_value=(rows,groups,native,{r:banks[r] for r in study.ROLES[:2]},real,binding)))
            stack.enter_context(patch.object(study,'bind_states',return_value=state))
            class Deploy:
                def __init__(self,*args):
                    self.proof={a:dict(state=st[a],qweight_sha256={'a':'gptq' if a in study.NEW else 'svd'},
                                up_hashes=signatures[a],capability=[12,0],gpu='RTX 5090',installed_native=1) for a in study.ROLES}
            stack.enter_context(patch.object(study,'Deployment',Deploy))
            stack.enter_context(patch.object(study.parent,'runtime'))
            def measure(folder,rs,arms,run,scorer,deploy):
                if deploy is not None: quality.extend(arms)
                return ({'reference':real,**{a:banks[a] for a in arms}},dict(order_sha256='order',scores={a:scores[a] for a in arms},
                        feature_sha256={a:a for a in arms},ordered_receipts_sha256='rows'))
            def benchmark(folder,deploy,rs,arms,run):
                if deploy is not None:
                    timing.extend(arms)
                    study.joint.record(folder/'latency.json',dict(order=study.grid.timing_order(rs,arms)))
                return {a:1+.05*i for i,a in enumerate(arms)}
            stack.enter_context(patch.object(study.grid,'measure',side_effect=measure))
            stack.enter_context(patch.object(study.grid,'benchmark',side_effect=benchmark))
            for name,data in [('protocol.json',protocol),('implementation.json',binding),('state_binding.json',state)]:
                study.joint.record(out/name,data)
            with self.assertRaises(FileNotFoundError):
                study.run('verify')
            study.run('bind')
            self.assertFalse((out/'fid_latency.png').exists())
            study.run('run')
            self.assertEqual(quality,list(study.NEW))
            self.assertEqual(timing,list(study.ROLES))
            data=study.read(out/'results.json')
            effects=data['contrasts']
            for name,value in [('primary_gptq_full_minus_gptq',48.),('full_minus_gptq',-15.),
                               ('interaction',39.),('full_minus_svd',9.)]:
                record=effects[name]['fid']
                self.assertAlmostEqual(record['value'],value,places=8)
                np.testing.assert_allclose(record['deleted'],[value]*10,atol=1e-9)
            with Image.open(out/'fid_latency.png') as image:
                self.assertGreater(image.width,600)
            study.run('verify')
            (out/'report.md').write_text('altered')
            with self.assertRaises(ValueError):
                study.run('verify')


if __name__=='__main__':
    unittest.main()
