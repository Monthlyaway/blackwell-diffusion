"""CPU regressions for the public deployment receipts and paired FID direction."""
from contextlib import ExitStack
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import flux_lite_public_comparison as compare


class PublicLiteTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        self.out = self.root / 'results'
        self.out.mkdir()
        self.design = self.out / 'quality_design.json'
        self.clock_design = self.out / 'clock_design.json'
        self.save(self.design, {'split': 'quality'})
        self.save(self.clock_design, {'split': 'clock'})
        self.driver = self.root / 'worker.py'
        self.driver.write_text('# original')
        for key, value in [('ROOT', self.root), ('OUT', self.out), ('WORKER', self.driver)]:
            stack.enter_context(patch.object(compare, key, value))
        self.backend = 'lite'
        self.noise = self.out / 'lite_noise.json'
        self.save(self.noise, dict(torch='2.11.0+cu128', diffusers='0.44.0.dev0'))
        self.abi = self.out / 'lite_abi.json'
        self.save(self.abi, {'metadata': 1})
        self.runtime = dict(torch='2.11.0+cu128', diffusers='0.44.0.dev0', cuda='12.8',
                            device='NVIDIA GeForce RTX 5090', tf32=dict(matmul=False, cudnn=True),
                            encoder_provenance_sha256=compare.ENCODER, base_sha256=compare.BASE_FILES,
                            checkpoint_sha256=compare.WEIGHTS['lite'], noise_preflight_sha256=compare.digest(self.noise),
                            abi_sha256=compare.digest(self.abi), nvfp4_modules=418, awq_modules=76)

    @staticmethod
    def save(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))

    def info(self, design):
        return dict(backend=self.backend, design_sha256=compare.digest(design),
                    driver_sha256=compare.digest(self.driver), runtime=copy.deepcopy(self.runtime))

    def test_rank_deficient_fid_and_paired_difference(self):
        # Exactly one nonconstant coordinate in a feature space larger than the panel.
        real = np.zeros((16, 32), dtype=np.float32)
        real[:, 0] = np.arange(16)
        control = real.copy()
        control[:, 0] += 2
        candidate = real.copy()
        candidate[:, 0] += 1
        result = compare.numerical({'lite': candidate, 'official': control}, real)
        self.assertAlmostEqual(result['terms']['official']['fid'], 4.)
        self.assertAlmostEqual(result['terms']['lite']['fid'], 1.)
        self.assertAlmostEqual(result['paired']['full']['difference'], -3.)
        np.testing.assert_allclose(result['paired']['approximate_t95'], [-3., -3.], atol=1e-10)
        np.testing.assert_array_equal(np.sort(np.ravel(result['paired']['omitted_indices'])), np.arange(16))

    def test_render_rejects_changed_pixels_seed_and_driver(self):
        dest = self.out / 'lite' / 'smoke'
        path = dest / 'images' / 'one.png'
        path.parent.mkdir(parents=True)
        img = Image.new('RGB', (1024, 1024), color='red')
        img.save(path)
        rows = [dict(id='prompt1', filename='one', seed=17)]
        entry = dict(**rows[0], path=str(path.relative_to(self.root)), sha256=compare.digest(path))
        info = dict(self.info(self.design), stage='smoke')
        self.save(dest / 'execution.json', info)
        self.save(dest / 'schedule.json', compare.SCHEDULE)
        receipt = dict(**info, rows=[entry], schedule=compare.SCHEDULE)
        self.save(dest / 'render.json', receipt)

        def verify():
            return compare.verify_render('lite', self.design, dest, rows)

        self.assertEqual(verify(), [path])
        entry['seed'] += 1
        self.save(dest / 'render.json', receipt)
        with self.assertRaisesRegex(ValueError, 'image/seed'):
            verify()
        entry['seed'] -= 1
        self.save(dest / 'render.json', receipt)
        self.driver.write_text('# changed')
        with self.assertRaisesRegex(ValueError, 'worker'):
            verify()
        self.driver.write_text('# original')
        Image.new('RGB', (1024, 1024), color='blue').save(path)
        with self.assertRaisesRegex(ValueError, 'image/seed'):
            verify()

    def test_clock_rejects_mismatched_prompts_median_or_target(self):
        rows = [dict(id=f'id{i}', seed=i) for i in range(13)]
        samples = [dict(r, seconds=i+1.) for i, r in enumerate(rows)]
        clock = dict(**self.info(self.clock_design), schedule=compare.SCHEDULE, samples=samples[3:],
                     warmup_samples=samples[:3], warmup=3, repeats=10, median_seconds=8.5,
                     scope='same', peak_torch_allocated_bytes=512, peak_torch_reserved_bytes=768)
        path = self.out / 'lite' / 'latency.json'
        self.save(path, clock)
        self.assertEqual(compare.clocks('lite', rows)['seconds'], 8.5)
        for key, value, message in [('median_seconds', 8., 'median'), ('samples', samples[2:12], 'rows'),
                                    ('runtime', dict(self.runtime, nvfp4_modules=304), 'ABI')]:
            with self.subTest(key=key):
                self.save(path, dict(clock, **{key: value}))
                with self.assertRaisesRegex(ValueError, message):
                    compare.clocks('lite', rows)


if __name__ == '__main__':
    unittest.main()
