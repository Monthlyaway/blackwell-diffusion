"""CPU regressions for FID140 coordinate decisions on physical K gains."""
from contextlib import ExitStack, nullcontext
from io import BytesIO
from math import inf, nextafter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import pixart_pooled_coordinate as coord


class CoordinateDecisionTests(TestCase):
    def test_neighbor_choice_controls_the_only_reachable_pattern_step(self):
        cases = (
            (10., 11., 12., coord.ANCHOR, None),
            (10., 10., 10., coord.ANCHOR, None),
            (10., 10., 12., coord.ANCHOR, None),
            (10., 12., 10., coord.ANCHOR, None),
            (10.,  8.,  9., coord.LOW, coord.FAR_LOW),
            (10.,  9.,  8., coord.HIGH, coord.FAR_HIGH),
            (10.,  8.,  8., coord.LOW, coord.FAR_LOW),
            (10., nextafter(10., -inf), 10., coord.LOW, coord.FAR_LOW),
        )
        for anchor, low, high, best, next_role in cases:
            with self.subTest(anchor=anchor, low=low, high=high):
                # Reverse dictionary order to ensure ties follow the registered priority.
                scores = {coord.HIGH:high, coord.LOW:low, coord.ANCHOR:anchor}
                self.assertEqual(coord.choose_neighbors(scores), (best, next_role))
                if next_role is not None:
                    k0, v0 = coord.POINTS[coord.ANCHOR]
                    k1, v1 = coord.POINTS[best]
                    k2, v2 = coord.POINTS[next_role]
                    self.assertEqual((k2-k1, v1, v2), (k1-k0, v0, v0))
                    self.assertEqual(abs(k2-k1), .125)

    def test_pattern_must_improve_its_current_neighbor(self):
        for first, continuation in ((coord.LOW, coord.FAR_LOW), (coord.HIGH, coord.FAR_HIGH)):
            for value, expected in ((9., continuation), (10., first), (11., first)):
                with self.subTest(first=first, value=value):
                    self.assertEqual(coord.choose_pattern(first, 10., continuation, value), expected)
            opposite = coord.FAR_HIGH if first == coord.LOW else coord.FAR_LOW
            with self.assertRaises(ValueError):
                coord.choose_pattern(first, 10., opposite, 1.)

    def test_incomplete_or_nonfinite_fids_cannot_choose_a_direction(self):
        scores = {coord.ANCHOR:100., coord.LOW:99., coord.HIGH:102.}
        for malformed in (dict(scores, **{coord.HIGH:float('nan')}),
                          {coord.ANCHOR:10., coord.LOW:9.},
                          dict(scores, **{coord.FAR_HIGH:1.})):
            with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                coord.choose_neighbors(malformed)
        with self.assertRaises(ValueError):
            coord.choose_pattern(coord.LOW, 1., coord.FAR_LOW, float('nan'))

    def test_pooled_score_reverses_the_subset_mean_and_replays_without_rendering(self):
        # The low arm reproduces the reference mixture when the two subsets are combined.
        # Averaging its subset FIDs would incorrectly prefer the collapsed high arm.
        mat = np.zeros((140,2048), dtype=np.float32)
        mat[:40,0], mat[40:,0] = -1., .4
        real = np.zeros((2500,2048), dtype=np.float32)
        real[:714,0], real[714:,0] = -1., .4
        pts = [coord.LOW, coord.HIGH]
        physical = {a:a+"-weights" for a in pts}
        image = Image.new('RGB',(1024,1024))
        encoded = BytesIO()
        image.save(encoded, format='PNG')
        png = encoded.getvalue()
        deploy = Mock()
        deploy.image.return_value = image
        runtime = Mock(return_value=(deploy, SimpleNamespace(enabled=nullcontext)))
        def features(paths):
            return mat if paths[0].parent.name == coord.LOW else np.zeros_like(mat)

        with ExitStack() as stack:
            root = Path(stack.enter_context(TemporaryDirectory()))
            source = root/'reference.png'
            source.write_bytes(png)
            rows = [dict(filename=str(i), id='prompt'+str(i), seed=i, category=str(i%10),
                         reference_image=str(source)) for i in range(140)]
            stack.enter_context(patch.object(coord.parent,'ROOT',root))
            stack.enter_context(patch.object(coord.grid,'score_precision',nullcontext))
            stack.enter_context(patch.object(coord.grid,'ImageEvaluator',
                                            return_value=SimpleNamespace(fid_features=features)))
            stack.enter_context(patch.object(coord.grid,'atomic_save_png',
                                            side_effect=lambda img,p:p.write_bytes(png)))
            folder = root/'neighbors'
            args = (folder, pts, rows, real, physical, {}, 'run','parent-selection',runtime)
            initial = coord.measure_phase(*args, replay=False)
            low, high = (initial['scores'][arm] for arm in pts)
            self.assertLess(low[coord.FIELD], high[coord.FIELD])
            self.assertGreater(40*low['fid40_real2500']+100*low['fid100_real2500'],
                               40*high['fid40_real2500']+100*high['fid100_real2500'])
            self.assertAlmostEqual(low[coord.FIELD], coord.pool.fid_terms(mat,real)['fid'], places=10)
            self.assertEqual(low['pooled_features_sha256'], coord.data.array_sha(mat))
            self.assertEqual((initial['n'],initial['real_n'],initial['new_images']), (140,2500,280))
            self.assertEqual(deploy.image.call_count, 280)
            self.assertEqual(coord.measure_phase(*args, replay=True), initial)
            runtime.assert_called_once_with()
            self.assertEqual(deploy.image.call_count, 280)
            (folder/'images'/coord.LOW/'13.png').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'image or receipt changed'):
                coord.measure_phase(*args,replay=True)
            self.assertEqual(deploy.image.call_count, 280)

    def test_incomplete_fit_has_no_read_only_deployment(self):
        with TemporaryDirectory() as tmp, patch.object(coord,'OUT',Path(tmp)):
            with self.assertRaisesRegex(ValueError,'Complete coordinate training'):
                coord.verify_fit()


if __name__ == '__main__':
    main()
