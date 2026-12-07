"""CPU regression checks for the physical trajectory-gradient experiment."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock,patch

import pixart_trajectory_gain as trainer

import numpy as np

from pixart_trajectory_gain import BASE,CENTER,choose,direction,packed_weights,proposals
from pixart_trajectory_panel import load


class TrajectoryGainTest(unittest.TestCase):
    def test_normalized_descent_and_zero(self):
        grad=np.array([-.1,.4])
        unit=direction(grad)
        self.assertLess(np.dot(unit,grad),0)
        np.testing.assert_array_equal(unit,[.25,-1.0])
        np.testing.assert_array_equal(direction([0,0]),[0,0])
        with self.assertRaises(ValueError):
            direction([np.nan,0])

    def test_shared_center_is_scored_once(self):
        with TemporaryDirectory() as tmp, patch.object(trainer,'OUT',Path(tmp)):
            folder=Path(tmp)
            (folder/'protocol.json').write_text('{}')
            rows=[{'id':str(i)} for i in range(3)]
            paths=[folder/str(i) for i in range(3)]
            for i,p in enumerate(paths):
                p.write_bytes(bytes([i]))
            feature=np.random.default_rng(10).normal(size=(3,2048)).astype(np.float32)
            metric=Mock()
            metric.fid_features.return_value=feature
            spec={'scorer':{'mode':'clean'},'center':[.5,.5]}
            for _ in range(2):
                np.testing.assert_array_equal(trainer.shared_center_features(metric,rows,paths,spec),feature)
            metric.fid_features.assert_called_once_with(paths)
            paths[1].write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'center image bytes'):
                trainer.shared_center_features(metric,rows,paths,spec)

    def test_physical_aliases_and_selection(self):
        spec,panels=load()
        self.assertEqual([len(panels[k]) for k in ('fit','search','confirm')],[40,100,400])
        points=proposals(spec['center'],{'full':[1,1],'terminal':[0,0]})
        bank,aliases,hashes=packed_weights(points)
        self.assertEqual(aliases['full_1'],BASE)
        self.assertEqual(aliases['terminal_0'],CENTER)
        self.assertEqual(hashes['terminal_1'],hashes[CENTER])
        self.assertEqual(set(bank),{BASE,CENTER,'full_0'})
        scores={k:{'fid':v} for k,v in [(BASE,20.),(CENTER,35.),('full_0',20.)]}
        self.assertEqual(choose(points,aliases,scores),{'full':'full_0','terminal':CENTER})


if __name__=='__main__':
    unittest.main()
