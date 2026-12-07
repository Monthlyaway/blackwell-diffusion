"""CPU checks for FID-only selection, packed depth scope, cohort isolation and donor replay."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

import sana_public_bias_fid as experiment


class SelectionTests(unittest.TestCase):
    def test_image_fid_selects_all_arms_and_ties_prefer_stock(self):
        for arm in experiment.ARMS:
            scores = {a:{'fid':float(a != arm)} for a in experiment.ARMS}
            self.assertEqual(experiment.choose(scores), arm)
        tied = {a:{'fid':12.} for a in reversed(list(experiment.ARMS))}
        self.assertEqual(experiment.choose(tied), 'stock')
        tied['early']['fid'] = np.nan
        with self.assertRaises(ValueError):
            experiment.choose(tied)
        del tied['early']
        with self.assertRaises(ValueError):
            experiment.choose(tied)

    def test_packed_identity_checks_early_depth_and_stock(self):
        class Overlay:
            def __init__(self, ignore_depth=False):
                self.original = {k:torch.tensor([1.], dtype=torch.bfloat16) for k in experiment.adapter.KEYS}
                self.ignore_depth = ignore_depth

            def weights(self, gain, blocks):
                return {k:v + (gain if self.ignore_depth or blocks is None or int(k.split('.')[1]) in blocks else 0.)
                        for k,v in self.original.items()}

        ids, bank = experiment.packed_identities('pinned', Overlay())
        self.assertEqual(ids['stock'], 'pinned')
        self.assertEqual(len(set(bank.values())), 4)
        with self.assertRaises(ValueError):
            experiment.packed_identities('pinned', Overlay(ignore_depth=True))

    def test_confirmation_loads_exported_packed_bytes_and_restores_stock(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(experiment, 'OUT', Path(tmp)):
            overlay = Mock()
            overlay.original = {k:torch.zeros(2304, dtype=torch.bfloat16) for k in experiment.adapter.KEYS}
            saved = {k:x + 1. for k,x in overlay.original.items()}
            archive = Path(tmp)/'selected_biases.safetensors'
            experiment.adapter.export(archive, saved)
            experiment.stock.freeze(Path(tmp)/'selection.json', {'selected':'full', 'packed_biases_sha256':experiment.digest(archive)})
            spec = dict(packed_biases_sha256={a:experiment.study.objhash({k:experiment.adapter.tensor_sha(t) for k,t in b.items()})
                        for a,b in [('stock',overlay.original),('full',saved)]})
            pipe = Mock()
            block = Mock()
            pipe.transformer.transformer_blocks = [block]
            with patch.object(experiment.stock,'load_public',return_value=pipe):
                deployed = experiment.Deployment(overlay,spec,'full')
            deployed.activate('stock')
            block.m.loadDict.assert_not_called()
            deployed.activate('full')
            deployed.activate('stock')
            for call,expected in zip(block.m.loadDict.call_args_list, (saved, overlay.original), strict=True):
                bank, partial = call.args
                self.assertIs(partial, True)
                self.assertTrue(all(torch.equal(bank[k],v) for k,v in expected.items()))
            overlay.weights.assert_not_called()

    def test_reject_duplicate_captions_and_references(self):
        def rows(n, offset):
            return [dict(id=str(i), prompt='prompt '+str(i), category='class'+str(i%10), reference_image='/tmp/r'+str(i))
                    for i in range(offset, offset+n)]
        search, confirm, fit = rows(80,0), rows(400,80), rows(16,480)
        with patch.object(experiment, 'digest', side_effect=lambda x: str(x)):
            experiment.check_panels(search, confirm, fit)
            fit[0]['prompt'] = search[0]['prompt'].upper()
            with self.assertRaises(ValueError):
                experiment.check_panels(search, confirm, fit)
            fit[0]['prompt'] = 'new'
            confirm[0]['reference_image'] = search[0]['reference_image']
            with self.assertRaises(ValueError):
                experiment.check_panels(search, confirm, fit)


class ConfirmationTests(unittest.TestCase):
    def test_confirm_and_replay_stock_alias_and_distinct_winner(self):
        for winner in ('stock','early'):
            with self.subTest(winner=winner), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                out = base/'fold'
                old = base/'release'
                old.mkdir()
                out.mkdir()
                (out/'selection.json').write_text('{}')
                (old/'latency.json').write_text('{}')
                rng = np.random.default_rng(140)
                prior = rng.normal(size=(400,5))
                real = rng.normal(size=(400,5))
                rows = [dict(category=str(i%10), id=str(i)) for i in range(400)]
                new = prior + .1
                scorer = {}
                spec = dict(physical={a:a for a in experiment.ARMS}, scorer=scorer)
                folder = out/'confirm400'
                folder.mkdir()
                (folder/'latency.json').write_text('{}')
                measured = dict(run='run', scores={'early':experiment.study.fid_terms(new,real)})
                with patch.multiple(experiment, OUT=out, ROOT=base), patch.object(experiment.stock, 'OUT', old), \
                     patch.object(experiment, 'stock_bank', return_value=(prior,real,1.2,'donor')), \
                     patch.object(experiment, 'execution', return_value=(folder,'run')), \
                     patch.object(experiment, 'deployment') as load, \
                     patch.object(experiment.study, 'measure', return_value=({'early':new,'reference':real},measured)) as measure, \
                     patch.object(experiment.study, 'benchmark', return_value={'stock':1.15,'early':1.12}) as bench:
                    for verify in [False, True]:
                        experiment.confirm(rows, None, spec, winner, 'trace', verify=verify)
                    result = experiment.read(out/'confirmation.json')
                    self.assertEqual(experiment.read(out/'completion.json')['confirmation_sha256'], experiment.digest(out/'confirmation.json'))
                    if winner == 'stock':
                        measure.assert_not_called()
                        load.assert_not_called()
                        bench.assert_not_called()
                        self.assertEqual(result['new_images'], 0)
                        self.assertEqual(result['selected_minus_stock']['intervals']['fid']['approximate_t95'], [0.,0.])
                    else:
                        self.assertEqual(result['new_images'], 400)
                        self.assertEqual(load.call_count, 1)
                        self.assertIsNone(measure.call_args.args[-1])
                        self.assertIsNone(bench.call_args.args[1])
                        self.assertNotEqual(result['selected_minus_stock']['full']['delta']['fid'], 0.)
                        measure.return_value = ({'early':new, 'reference':real + 1.}, measured)
                        with self.assertRaisesRegex(ValueError, 'real features'):
                            experiment.confirm(rows, None, spec, winner, 'trace', verify=True)


if __name__ == '__main__':
    unittest.main()
