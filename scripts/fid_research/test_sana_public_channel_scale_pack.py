from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from safetensors.torch import load_file
import torch

import sana_public_channel_scale_pack as pack


class ScalePacking(unittest.TestCase):
    def test_layout_rounding_padding_and_zero_alias(self):
        x = torch.ones(pack.PADDED, dtype=torch.bfloat16)
        x[pack.WIDTH:] = torch.arange(pack.PADDED-pack.WIDTH).float()
        x[-1] = -0.
        delta = torch.zeros(pack.WIDTH, dtype=torch.float32)
        # Around 1: BF16 spacing 2^-7; exact half values use the even endpoint.
        delta[:4] = torch.tensor([2.**-8, 3.*2.**-8, 0.51171875*2.**-7, 2.**-8 + 2.**-31])
        raw = pack.PACK.pack_scale(x[:,None], -1).flatten()
        self.assertTrue(pack.same_words(raw,pack.change_scale(raw,delta,-0.)))
        y = pack.packed_vector(pack.change_scale(raw,delta,1.))
        self.assertEqual(y[:4].tolist(),[1.,1.+2.*2.**-7,1.+2.**-7,1.+2.**-7])
        self.assertTrue(pack.same_words(y[4:],x[4:]))
        self.assertTrue(pack.same_words(pack.packed_vector(raw),x))
        for gain in [float('nan'),float('inf'),-1e5,1e45]:
            with self.assertRaises(ValueError):
                pack.change_scale(raw,delta,gain)
        with self.assertRaises(ValueError):
            pack.change_scale(raw,delta.half(),1.)

    def test_archived_targets_and_reversible_partial_export(self):
        stock = pack.read_stock()
        delta = {k:pack.logical_scale(v)[:pack.WIDTH].float()*.25 for k,v in stock.items()}
        with TemporaryDirectory() as folder:
            d = Path(folder)/'fit.safetensors'
            sha = pack.save_deltas(d,delta)
            self.assertEqual(pack.save_deltas(d,delta),sha)
            self.assertEqual(set(pack.load_deltas(d,sha)),set(pack.KEYS))
            with self.assertRaisesRegex(ValueError,'Changed'):
                pack.load_deltas(d,'invalid')
            with self.assertRaisesRegex(ValueError,'exactly 20'):
                pack.save_deltas(d, {pack.KEYS[0]:delta[pack.KEYS[0]]})
            adapter = pack.ScaleAdapter(d,sha)
            layer = Mock()
            adapter.install(layer,1.)
            adapter.install(layer,0.)
            first,zero = [args.args for args in layer.m.loadDict.call_args_list]
            self.assertEqual((first[1],zero[1]),(True,True))
            self.assertEqual(set(first[0]),set(pack.KEYS))
            for k,v in stock.items():
                self.assertTrue(pack.same_words(pack.packed_vector(first[0][k])[:pack.WIDTH],
                    (pack.logical_scale(v)[:pack.WIDTH].double()*1.25).bfloat16()))
                self.assertTrue(pack.same_words(pack.packed_vector(first[0][k])[pack.WIDTH:],
                                               pack.logical_scale(v)[pack.WIDTH:]))
                self.assertTrue(pack.same_words(zero[0][k],v))
            path = Path(folder)/'physical.safetensors'
            result = pack.save_overlay(path,first[0])
            self.assertEqual(pack.save_overlay(path,first[0]),result)
            with self.assertRaisesRegex(ValueError,'differs'):
                pack.save_overlay(path,zero[0])
            saved = load_file(path)
            self.assertEqual(set(saved),set(pack.KEYS))
            self.assertTrue(all(pack.same_words(saved[k],first[0][k]) for k in pack.KEYS))


if __name__ == '__main__':
    unittest.main()
