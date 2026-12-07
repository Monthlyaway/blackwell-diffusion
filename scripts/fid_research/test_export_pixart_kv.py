"""CPU tests for exporting the coordinate and fixed-reference FID winners."""
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

import export_pixart_kv as exporter
import pixart_pooled_coordinate as coordinate
import pixart_search_reference_choice as reference
import run_experiments


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(TemporaryDirectory()))
        for module, name, value in (
                (coordinate, 'OUT', self.root/'coordinate'), (reference, 'OUT', self.root/'reference'),
                (exporter, 'CONFIG', self.root/'parent/config.json'), (exporter, 'STATE', self.root/'parent/state'),
                (exporter, 'ROOT', self.root), (run_experiments, 'ROOT', self.root)):
            self.stack.enter_context(patch.object(module, name, value))

    def test_missing_search_results_leave_no_files(self):
        for role in ('coordinate', 'reference'):
            with self.subTest(role=role), self.assertRaises(FileNotFoundError):
                exporter.export(role, self.root/'weights'/role)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_authenticated_coordinate_exports_candidate_or_retained_anchor(self):
        path = coordinate.OUT/'fit.json'
        for name in (coordinate.LOW, coordinate.ANCHOR):
            with self.subTest(name=name):
                selected = dict(winner=name, gains=coordinate.POINTS[name], selected_physical=name+'-weights',
                                advance=name!=coordinate.ANCHOR)
                write_json(path, selected)
                with patch.object(coordinate, 'verify_fit', return_value=selected) as replay:
                    self.assertEqual(exporter.frozen('coordinate'), (path, selected['gains'], selected['selected_physical']))
                    replay.assert_called_once_with()
                self.assertFalse((coordinate.OUT/'confirm').exists())

    def test_reference_uses_fixed_2500_winner_from_replayed_six_arm_search(self):
        path = reference.OUT/'selection.json'
        large, matched = reference.LARGE, reference.MATCHED
        names = reference.ELIGIBLE
        winners = {large:'terminal_1', matched:'full_0'}
        points = {name:[i/8, (i+1)/8] for i, name in enumerate(names)}
        physical = {name:'hash-'+name for name in names}
        result = dict(n=100, real_n={large:2500, matched:100}, points=points, physical=physical, winners=winners,
                      selected_physical={key:physical[value] for key, value in winners.items()},
                      scores={key:{name:dict(fid=float(name!=winner)) for name in names} for key, winner in winners.items()})
        write_json(path, result)
        spec, panels = {'scorer':'fixture'}, {'fit':[{'id':'train'}], 'search':[{'id':'query'}]}
        with (patch.object(reference.parent, 'load', return_value=(spec, panels)) as load,
              patch.object(reference, 'register', return_value='impl') as register,
              patch.object(reference, 'select', return_value=result) as select):
            self.assertEqual(exporter.frozen('reference'), (path, points[winners[large]], physical[winners[large]]))
            load.assert_called_once_with()
            register.assert_called_once_with(spec, panels['fit'])
            select.assert_called_once_with(spec, panels, 'impl')

    def test_repacked_coordinate_hash_rejects_forged_weight(self):
        # Exercise the real CPU Nunchaku packer and the directory fingerprint on a 280-layer fixture.
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old_threads)
        exporter.STATE.mkdir(parents=True)
        logical = torch.arange(1152*32, dtype=torch.int32).view(1152,32).remainder(31).bfloat16()
        state = dict(up=logical, extra=torch.tensor(91))
        tensors = {}
        for index, name in enumerate(exporter.KV):
            torch.save(state, exporter.STATE/(name+'.pt'))
            tensors[name] = exporter.pack_up((logical+index).bfloat16())
        names = list(exporter.KV)
        for i in range(280-len(names)):
            name = f'other.{i}'
            (exporter.STATE/(name+'.pt')).write_bytes(b'unchanged')
            names.append(name)
        write_json(exporter.CONFIG, dict(state_fingerprint=exporter.state_fingerprint(exporter.STATE)))
        write_json(exporter.CONFIG.parent/'layer_metadata.json', {name:{} for name in names})
        hashes = {name:exporter.sha_tensor(tensor) for name, tensor in tensors.items()}
        path = coordinate.OUT/'fit.json'
        checkpoint = coordinate.OUT/'fit/winner_packed.pt'
        checkpoint.parent.mkdir(parents=True)
        torch.save(tensors, checkpoint)
        chosen = dict(winner=coordinate.LOW, advance=True, gains=coordinate.POINTS[coordinate.LOW],
                      selected_physical=exporter.objhash(hashes), packed_sha256=exporter.digest(checkpoint),
                      packed_weights=str(checkpoint.relative_to(self.root)))
        write_json(path, chosen)
        output = self.root/'export'
        with patch.object(coordinate, 'verify_fit', side_effect=lambda: exporter.read(path)):
            receipt = exporter.export('coordinate', output)
            self.assertEqual(receipt['packed_kv_sha256'], chosen['selected_physical'])
            self.assertEqual((receipt['layer_count'], receipt['kv_projections']), (280,56))
            self.assertEqual(exporter.export('coordinate', output), receipt)
            name = exporter.KV[1]
            weight = output/(name+'.pt')
            deployed = torch.load(weight, map_location='cpu', weights_only=True)
            torch.testing.assert_close(deployed['up'], logical+1)
            self.assertTrue(torch.equal(deployed['extra'], state['extra']))
            # Rehash the edited export to exercise the physical winner check beyond directory integrity.
            deployed['up'].zero_()
            torch.save(deployed, weight)
            write_json(output/'export.json', dict(receipt, state_fingerprint=exporter.state_fingerprint(output)))
            with self.assertRaisesRegex(ValueError, 'physical search weights'):
                exporter.export('coordinate', output)
            # A rehashed source checkpoint must still match the winner recorded by the FID search.
            tensors[name] = tensors[exporter.KV[0]]
            torch.save(tensors, checkpoint)
            write_json(path, dict(chosen, packed_sha256=exporter.digest(checkpoint)))
            with self.assertRaisesRegex(ValueError, 'selected 56 physical ups'):
                exporter.export('coordinate', self.root/'forged')
            self.assertFalse((self.root/'forged').exists())


if __name__ == '__main__':
    unittest.main()
