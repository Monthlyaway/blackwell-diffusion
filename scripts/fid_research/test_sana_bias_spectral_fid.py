from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import sana_bias_spectral_fid as study


class SpectralForecast(unittest.TestCase):
    def test_agreement_is_per_signed_full_fid_band(self):
        make = lambda values: [dict(fid=v) for v in values]
        result = study.predictions(make([1,-2,0,-1]),make([0.2,-0.4,0.7,0.8]))
        self.assertEqual(result['kept'], [True,True,False,False])
        self.assertAlmostEqual(result['deltas']['concordant'],-0.2)
        self.assertAlmostEqual(result['deltas']['ordinary'],1.3)
        self.assertEqual(result['deltas']['zero'],0.)

    def test_freeze_checks_first_ordinary_directory(self):
        with tempfile.TemporaryDirectory() as name, patch.object(study,'FINAL',Path(name)):
            study.untouched()
            (Path(name)/'ordinary').mkdir()
            with self.assertRaises(ValueError):
                study.untouched()


if __name__ == '__main__':
    unittest.main()
