import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from plot_flux_lite_public import PANEL, collect, include_on_confirmation


class PublicLitePanel(unittest.TestCase):
    def setUp(self):
        self.original=dict(model='flux',protocol='confirmation',method='official',fid=131.,count=256,steps=4,
                           resolution=1024,quality_manifest_sha256='panel',ids_sha256='ids')
        self.new=[dict(self.original,protocol=PANEL,method='lite_original_clock'),dict(self.original,protocol=PANEL,
                  method='public_lite',fid=132.)]

    def test_pending_has_no_points(self):
        with tempfile.TemporaryDirectory() as tmp:
            points,intervals=[],[]
            collect(SimpleNamespace(RESULTS=Path(tmp)),points,intervals)
            self.assertEqual((points,intervals),([],[]))
        self.assertEqual(include_on_confirmation([self.original],[]),[self.original])

    def test_identical_quality_different_clocks(self):
        self.assertEqual(include_on_confirmation([self.original],self.new),[self.original,*self.new])

    def test_incompatible_source_rejected(self):
        for change in ({'ids_sha256':'changed'},{'quality_manifest_sha256':'changed'},{'count':2000}):
            with self.subTest(change=change),self.assertRaises(ValueError):
                include_on_confirmation([self.original],[self.new[0],dict(self.new[1],**change)])
        with self.assertRaises(ValueError):
            include_on_confirmation([self.original],[dict(self.new[0],fid=2.),self.new[1]])
        with self.assertRaises(ValueError):
            include_on_confirmation([self.original],self.new[1:])


if __name__=='__main__':
    unittest.main()
