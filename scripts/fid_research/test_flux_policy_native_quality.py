import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import flux_policy_native_quality as study
from paired_fid_sensitivity import paired_sensitivity


class NativePolicyQuality(unittest.TestCase):
    def test_paired_real_and_generated_deletions(self):
        rng=np.random.default_rng(193)
        real=rng.standard_normal((40,64))
        one=rng.standard_normal((40,64))
        other=one+rng.standard_normal(one.shape)*.3
        stats=study.score_contrasts(dict(live=one,old_t5=other,identical=one.copy()),real)
        original=paired_sensitivity(one,other,real,10,20261207)
        p=stats['paired_live_minus']['old_t5']
        self.assertAlmostEqual(p['delta'],original['full']['difference'],places=9)
        np.testing.assert_allclose(p['t95'],original['approximate_t95'],atol=1e-9)
        self.assertEqual(stats['paired_live_minus']['identical']['t95'],[0.,0.])

    def test_verified_clock_is_required_and_closed_result_consumes_no_images(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            clock=root/'clock'
            clock.mkdir()
            qual=root/'quality'
            qual.mkdir()
            (clock/'protocol.json').write_text('{}')
            (clock/'gate.json').write_text('{}')
            path=clock/'completion.json'
            for eligible in (True,False):
                with self.subTest(eligible=eligible):
                    gate=qual/'gate.json'
                    gate.unlink(missing_ok=True)
                    path.write_text(json.dumps(dict(status='measured' if eligible else 'not_advanced',
                        gate=study.digest(clock/'gate.json'),protocol=study.digest(clock/'protocol.json'))))
                    marker=clock/'verified.sha256'
                    marker.write_text('incorrect')
                    with patch.object(study,'OUT',qual),patch.object(study,'EXECUTION',qual/'execution.json'), \
                         patch.object(study,'register',return_value='design'),patch.object(study.timer,'OUT',clock), \
                         patch.object(study.timer,'gate',return_value=eligible),patch.object(study.quality.prior,'rel',return_value='clock/completion.json'):
                        with self.assertRaises(ValueError):
                            study.qualified()
                        marker.write_text(study.digest(path)+'  clock/completion.json\n')
                        self.assertIs(study.qualified(),eligible)
                        self.assertEqual(json.loads(gate.read_text())['eligible'],eligible)
                        self.assertEqual((qual/'completion.json').exists(),not eligible)
                        self.assertFalse((qual/'execution.json').exists())
                        self.assertFalse((qual/'ordinary').exists())


if __name__=='__main__':
    unittest.main()
