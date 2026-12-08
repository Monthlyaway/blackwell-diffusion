import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import sana_midpoint_image_fid as experiment


class MidpointFIDTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.arange(40)%10
        self.real = np.random.default_rng(6001).normal(size=(40,5))
        self.direction = np.array([1.,0.,0.,0.,0.])

    def test_average_two_fids_and_tie_priority(self):
        banks = {}
        for k,p in enumerate(experiment.PASSES):
            banks[p] = dict(reference=self.real, stock=self.real+.1*self.direction,
                            mse=self.real+(0 if k==0 else 2)*self.direction, fd=self.real+1.1*self.direction)
        selected = experiment.search_stats(banks,self.labels)
        self.assertEqual((selected['winner'],selected['nonstock']),('stock','fd'))
        self.assertAlmostEqual(selected['fids']['mean']['mse'],2.)
        self.assertAlmostEqual(selected['contrasts']['mean']['mse_minus_fd']['value'],2.-1.1**2)
        for p in banks:
            banks[p].update({a:self.real for a in experiment.ARMS})
        tied = experiment.search_stats(banks,self.labels)
        self.assertEqual((tied['winner'],tied['nonstock']),('stock','fd'))
        banks['search-b']['reference'] = self.real[::-1]
        with self.assertRaisesRegex(ValueError,'different real'):
            experiment.search_stats(banks,self.labels)

    def test_four_arm_holdout_even_when_stock_wins(self):
        roles = experiment.roles_for('confirm','fd')
        self.assertEqual(roles,dict(native_stock=('native','stock'),bf16_stock=('bf16','stock'),
                                    native_selected=('native','fd'),bf16_selected=('bf16','fd')))
        for stage in experiment.PASSES:
            self.assertEqual(experiment.roles_for(stage),{a:('native',a) for a in experiment.ARMS})
        with self.assertRaises(ValueError):
            experiment.roles_for('confirm','stock')
        shifts = dict(native_stock=2.,native_selected=.5,bf16_stock=1.,bf16_selected=.75)
        banks = {a:self.real+k*self.direction for a,k in shifts.items()}
        out = experiment.cfg.confirm_stats(dict(banks,reference=self.real),self.labels)
        difference = (.5**2-2**2)-(.75**2-1**2)
        self.assertAlmostEqual(out['contrasts']['quantization_interaction']['value'],difference)
        for t in out['contrasts']['quantization_interaction']['t95']:
            self.assertAlmostEqual(t,difference)

    def test_search_receipts_require_two_different_processes(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(experiment,'OUT',Path(tmp)):
            folders = {}
            for i,p in enumerate(experiment.PASSES):
                banks = {a:self.real+(j+1)*.2*self.direction for j,a in enumerate(experiment.ARMS)}
                scores = {a:experiment.gaussian_fid(x,self.real) for a,x in banks.items()}
                receipt = dict(independent_fid=scores,calls=dict(processes=[['boot',11+i,72+i]]))
                folders[p] = (dict(banks,reference=self.real),receipt)
                experiment.freeze(experiment.OUT/p/'completion.json',receipt)
            spec = dict(schedules={a:[1.]*20 for a in experiment.ARMS})
            experiment.freeze(experiment.OUT/'protocol.json',spec)
            def mock_measure(phase, rows, roles, spec, *, replay):
                self.assertTrue(replay)
                self.assertEqual(roles,experiment.roles_for(phase))
                return folders[phase]
            with patch.object(experiment,'measure',side_effect=mock_measure), patch.object(experiment.study,'groups',return_value=self.labels):
                result = experiment.choose([None]*len(self.labels),spec,verify=False)
                self.assertEqual((result['winner'],result['nonstock'],result['fresh_images']),('stock','fd',240))
                self.assertEqual(result,experiment.choose([None]*len(self.labels),spec,verify=True))
                folders['search-b'][1]['calls'] = folders['search-a'][1]['calls']
                with self.assertRaisesRegex(ValueError,'share a process'):
                    experiment.choose([None]*len(self.labels),spec,verify=True)

    def test_row_audit_matches_pixels_and_all_arms_in_one_session(self):
        role = experiment.roles_for('search-a')
        schedules = {'stock':[1.]*20,'fd':[1.]+[.5]*18+[1.],'mse':[1.]+[.25]*18+[1.]}
        spec = dict(schedules=schedules,timesteps=list(range(20)),sigmas=list(range(21)),
                    stock_transformer='native-hash',bf16_transformer=dict(weights_sha256='teacher'))
        row = dict(id='x',filename='x',seed=78)
        class Fake:
            def activate(self, arm):
                self.arm=arm
            def image(self, arm, actual):
                self.trace = experiment.solver.expected_trace(spec,role[arm])
                return Image.new('RGB',(1024,1024),(1,2,3))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audit = experiment.QualityCalls(Fake(),root,'r',role,spec)
            for a in role:
                audit.activate(a)
                dest = root/'images'/a/'x.png'
                dest.parent.mkdir(parents=True)
                audit.image(a,row).save(dest)
            rec = experiment.audit_calls(root,[row],role,'r',spec)
            self.assertEqual(rec['n'],3)
            # A failed partial-row session may coexist with an intact completed row.
            other = experiment.QualityCalls(Fake(),root,'r',role,spec)
            other.activate('fd')
            other.image('fd',row)
            self.assertEqual(experiment.audit_calls(root,[row],role,'r',spec)['sessions'],2)
            # Matching pixels and roles across different sessions cannot certify a co-run row.
            (audit.session/'fd'/'x.json').unlink()
            with self.assertRaisesRegex(ValueError,'co-run'):
                experiment.audit_calls(root,[row],role,'r',spec)


if __name__ == '__main__':
    unittest.main()
