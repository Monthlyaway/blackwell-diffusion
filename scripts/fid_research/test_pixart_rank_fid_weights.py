"""CPU regression checks for the frozen-rank export and ordinary native weight attestation."""
from copy import deepcopy
import errno
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from safetensors import safe_open
import torch

from blackwell_quant.artifacts import load_state
from blackwell_quant.native import build_native
import pixart_rank_fid_weights as weights


class MixedCheckpointTest(unittest.TestCase):
    def test_fresh_replay_and_cross_filesystem_copy(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            donors = {name: root/name for name in ('r16','r32')}
            selected = {'k.pt': 'r32', 'v.pt': 'r16'}
            for name, folder in donors.items():
                folder.mkdir()
                for filename in selected:
                    (folder/filename).write_bytes((name+filename).encode())
            plan = {f: dict(donor=d, layer_sha256=weights.digest(donors[d]/f)) for f, d in selected.items()}
            for copy in (False, True):
                dest = root/str(copy)
                with self.assertRaisesRegex(ValueError, 'Missing'):
                    weights.materialize(dest, plan, donors, verify=True)
                if copy:
                    with patch.object(weights.os, 'link', side_effect=OSError(errno.EXDEV, 'cross-device')):
                        weights.materialize(dest, plan, donors)
                else:
                    weights.materialize(dest, plan, donors)
                weights.materialize(dest, plan, donors, verify=True)
                for filename, donor in selected.items():
                    self.assertEqual((dest/filename).read_bytes(), (donors[donor]/filename).read_bytes())
                    self.assertEqual((dest/filename).samefile(donors[donor]/filename), not copy)
                (dest/'k.pt').unlink()
                (dest/'k.pt').write_bytes(b'invalid-layer')
                with self.assertRaisesRegex(ValueError, 'differs'):
                    weights.materialize(dest, plan, donors)
                self.assertEqual((dest/'k.pt').read_bytes(), b'invalid-layer')

            swapped = deepcopy(plan)
            swapped['k.pt']['donor'] = 'r16'
            with self.assertRaisesRegex(ValueError, 'differ'):
                weights.materialize(root/'invalid', swapped, donors)
            self.assertFalse((root/'invalid').exists())

    def test_wrong_preexisting_directory_is_preserved(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)/'unrelated'
            dest.mkdir()
            (dest/'notes.txt').write_bytes(b'existing')
            with self.assertRaisesRegex(ValueError, 'differs'):
                weights.materialize(dest, {}, {})
            self.assertEqual((dest/'notes.txt').read_bytes(), b'existing')


class NativeIdentityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.registered = weights.prepare(verify=True)

    def test_native_cpu_sample_matches_complete_archive_and_base_bias(self):
        roles = self.registered['states']
        promoted = next(name for name, rank in roles['mix']['ranks'].items() if rank == 32)
        ordinary = next(name for name, rank in roles['mix']['ranks'].items() if rank == 16 and 'ff.net.0.' in name)
        with safe_open(weights.MODEL, framework='pt', device='cpu') as base:
            for role, name in [('r16', promoted), ('r32', promoted), ('mix', promoted), ('mix', ordinary)]:
                entry = roles[role]
                state = load_state(weights.ROOT/entry['path']/(name+'.pt'))
                native = build_native(**{k:state[k] for k in ('residual','down','up','smooth','permutation','scales','global_scale')},
                                      bias=base.get_tensor(name+'.bias').bfloat16())
                rank = entry['ranks'][name]
                signature, bias = weights.layer_signature(native, rank, 'cpu')
                self.assertEqual(signature, entry['packed_sha256'][name])
                self.assertEqual(bias, self.registered['packed_bias_sha256'][name])
                with self.assertRaisesRegex(ValueError, 'rank'):
                    weights.layer_signature(native, 48-rank, 'cpu')
                with self.assertRaisesRegex(ValueError, 'device'):
                    weights.layer_signature(native, rank, 'cuda')
                native.native.wtscale *= 2
                with self.assertRaisesRegex(ValueError, 'alpha'):
                    weights.layer_signature(native, rank, 'cpu')

    def test_replay_requires_recorded_mixed_not_uniform_projections(self):
        mixed = self.registered['states']['mix']
        proof = dict(role='mix', gpu='NVIDIA GeForce RTX 5090', capability=[12,0],
                     state_fingerprint=mixed['state_fingerprint'], packed_sha256=mixed['packed_sha256'],
                     metadata_sha256=mixed['metadata_sha256'], packed_bias_sha256=weights.hash_dict(self.registered['packed_bias_sha256']))
        weights.validate_readback(proof, 'mix', self.registered)
        for donor, rank in [('r16',32), ('r32',16)]:
            bad = deepcopy(proof)
            name = next(name for name, value in mixed['ranks'].items() if value == rank)
            bad['packed_sha256'][name] = self.registered['states'][donor]['packed_sha256'][name]
            with self.assertRaisesRegex(ValueError, 'differs'):
                weights.validate_readback(bad, 'mix', self.registered)
        with self.assertRaisesRegex(ValueError, 'differs'):
            weights.validate_readback(proof | {'packed_bias_sha256': 'corrupted'}, 'mix', self.registered)


if __name__ == '__main__':
    unittest.main()
