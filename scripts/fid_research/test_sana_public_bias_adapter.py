from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import torch

from sana_public_bias_adapter import BiasAdapter, KEYS, PACK, WIDTH, change_bias, export, packed_vector


class BiasPacking(unittest.TestCase):
    def setUp(self):
        # Use observable, nonzero padding to detect a layout or masking error.
        self.logical = torch.arange(2304).remainder(43).bfloat16()
        self.logical[-1] = -0.
        packed = PACK.pack_scale(self.logical[:, None], -1).flatten()
        self.overlay = BiasAdapter.__new__(BiasAdapter)
        self.overlay.original = {k: packed for k in KEYS}
        self.overlay.direction = {k: torch.linspace(-2, 2, WIDTH) for k in KEYS}

    def test_early_overlay_restores_late_blocks_and_padding(self):
        block = Mock()
        self.overlay.install(block, 1)
        self.overlay.install(block, .5, range(10))
        full, early = [args.args[0] for args in block.m.loadDict.call_args_list]
        self.assertEqual(set(early), set(KEYS))
        self.assertTrue(block.m.loadDict.call_args.args[1])
        for key in KEYS:
            self.assertFalse(torch.equal(full[key], self.overlay.original[key]))
            logical = packed_vector(early[key])
            expected = self.logical.clone()
            if int(key.split('.')[1]) < 10:
                expected[:WIDTH] = (expected[:WIDTH].float() + .5 * self.overlay.direction[key]).bfloat16()
            self.assertTrue(torch.equal(logical.view(torch.uint8), expected.view(torch.uint8)))
        for key, val in self.overlay.weights(0).items():
            self.assertTrue(torch.equal(val.view(torch.uint8), self.overlay.original[key].view(torch.uint8)))

    def test_export_refuses_to_overwrite_another_overlay(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'nested' / 'bias.safetensors'
            stock = self.overlay.weights(0)
            export(path, stock)
            export(path, stock)
            with self.assertRaises(ValueError):
                export(path, self.overlay.weights(1))

    def test_bad_block_or_overflow(self):
        with self.assertRaises(ValueError):
            self.overlay.weights(.5, [20])
        with self.assertRaises(ValueError):
            change_bias(self.overlay.original[KEYS[0]], self.overlay.direction[KEYS[0]], float('inf'))


if __name__ == '__main__':
    unittest.main()
