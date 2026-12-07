"""Reproduce the historical FID grid and exercise physical switches with the CPU lattice fixture."""
import unittest
from unittest.mock import patch

import torch

import pixart_lattice_fid_arms as subject
import test_pixart_lattice_deployment as fixture

kv = subject.kv


class CandidateTest(unittest.TestCase):
    def test_real_original_and_folded_banks(self):
        with patch.object(torch.cuda, '_lazy_init', side_effect=AssertionError('CUDA in CPU preparation')):
            banks, evidence = subject.prepare()
        self.assertEqual(evidence['signatures']['release'], kv.read(subject.SEARCH_EXEC)['packed_weights'])
        # Independent cross-checks from the complete folded baseline and factors of the half-gain arm.
        self.assertEqual(evidence['signatures']['hybrid'][kv.BASE], 'dfc6eec8bfd2f8da0d883b19c244824ea10ad76058a87033a19973e59d053741')
        self.assertEqual(evidence['signatures']['hybrid']['half_keys_values'], '07f3b4c66902498cf0fba52550399f1655b98148968ee14c3a9abd372bd665f6')
        for mode in subject.BACKENDS:
            self.assertEqual(list(banks[mode]),list(kv.POINTS))
            self.assertEqual(list(evidence['changed_layers'][mode].values()),[0,28,28,56,56])
            for candidate in kv.POINTS:
                self.assertEqual(evidence['signatures'][mode][candidate],kv.objhash(subject.layer_hashes(banks[mode][candidate])))


class SwitchingTest(unittest.TestCase):
    def setUp(self):
        self.env = fixture.TestDeployment()
        self.env.setUp()
        self.addCleanup(self.env.doCleanups)
        e = self.env.model
        e._prepare(self.env.core, self.env.g, None, '/unused')
        e.activate('release')
        self.factory = patch.object(subject.lattice, 'Deployment',return_value=e).start()
        self.addCleanup(patch.stopall)
        self.banks = {}
        for mode, matrix in [('release',self.env.u),('hybrid',self.env.gu)]:
            self.banks[mode] = {a:{n:matrix * (1+gain[int(n.endswith('to_v'))]) for n in kv.KV}
                                for a,gain in kv.POINTS.items()}
        self.choices = {'rb':('release',kv.BASE), 'hk':('hybrid','keys'), 'hv':('hybrid','values'),
                        'rv':('release','values')}

    def assert_stock(self, runner):
        self.assertIsNone(runner.current)
        self.assertIsNone(self.env.model.current)
        for n,c in self.env.core.items():
            self.assertTrue(torch.equal(c.proj_up,self.env.u) and torch.equal(c.proj_down,self.env.d))
            self.assertNotIn('quantize',vars(c))
        for n in kv.KV:
            self.assertTrue(torch.equal(self.env.model.release[n]['up'],self.env.u))
            self.assertTrue(torch.equal(self.env.model.folded[n]['up'],self.env.gu))

    def test_single_pipeline_routes_same_mode_refresh_and_roundtrip(self):
        runner = subject.Deployment(self.banks,self.choices)
        self.factory.assert_called_once()
        self.assert_stock(runner)
        self.assertEqual(set(runner.validation['arms']),set(self.choices))
        for a,(mode,point) in self.choices.items():
            self.assertEqual(runner.validation['arms'][a]['up_sha256'],kv.objhash(subject.layer_hashes(self.banks[mode][point])))
        with self.assertRaisesRegex(ValueError,'Activate'):
            runner.image('hk',{})
        runner.activate('hk')
        n = self.env.key
        previous = self.env.core[n].quantize
        self.assertTrue(torch.equal(self.env.core[n].proj_up,self.env.gu*2))
        count = self.env.fused.call_count
        runner.activate('hv')
        self.assertEqual(self.env.fused.call_count-count,56)
        self.assertIsNot(previous,self.env.core[n].quantize)
        self.assertTrue(torch.equal(self.env.core[n].proj_up,self.env.gu))
        self.assertTrue(torch.equal(self.env.core[kv.KV[1]].proj_up,self.env.gu*2))
        self.assertEqual(self.env.core[self.env.fo].quantize(1),('wheel',256,'fixed-hidden'))
        self.assertEqual(runner.image('hv',{'id':'1'}),'image')
        runner.activate('rv')
        self.assertNotIn('quantize',vars(self.env.core[n]))
        self.assertTrue(torch.equal(self.env.core[kv.KV[1]].proj_up,self.env.u*2))
        runner.restore()
        runner.restore()
        self.assert_stock(runner)
        runner.activate('hk')
        self.assertTrue(torch.equal(self.env.core[n].proj_up,self.env.gu*2))
        runner.restore()

    def test_interrupted_copy_restores_all_280_and_allows_retry(self):
        runner = subject.Deployment(self.banks,self.choices)
        runner.activate('hk')
        original = torch.Tensor.copy_
        attempts = [0]

        def copy_with_fault(target, value, *args, **kwargs):
            attempts[0] += 1
            if attempts[0] == 8:
                raise RuntimeError('interrupted copy')
            return original(target,value,*args,**kwargs)

        with patch.object(torch.Tensor, 'copy_', new=copy_with_fault):
            with self.assertRaisesRegex(RuntimeError, 'interrupted copy'):
                runner.activate('hv')
        self.assert_stock(runner)
        runner.activate('hv')
        self.assertTrue(torch.equal(self.env.core[kv.KV[1]].proj_up,self.env.gu*2))
        runner.restore()

    def test_bad_baseline_stops_before_generation(self):
        self.banks['hybrid'][kv.BASE][kv.KV[0]] *= 3
        with self.assertRaisesRegex(ValueError,'Resident base UPs differ'):
            subject.Deployment(self.banks, self.choices)
        self.assertIsNone(self.env.model.current)
        self.env.generate.assert_not_called()


if __name__ == '__main__':
    unittest.main()
