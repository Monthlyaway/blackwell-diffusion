"""CPU checks of same-cohort control routing, native producer resume and read-only replay."""
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import search_gains
import search_flux_gains
import unified_sana_flux_final5000 as study
from test_flux_dev_final5000 import FixtureCampaign
from test_sana_final5000 import Evaluator


class UnifiedFinalTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(TemporaryDirectory(dir=study.ROOT)))
        self.calls = Counter()
        self.rows, self.timed = self.make_rows(0, 8), self.make_rows(8, 13)
        self.manifest = self.root / 'final.json'
        self.timing_manifest = self.root / 'clock.json'
        study.save(self.manifest, self.rows)
        study.save(self.timing_manifest, self.timed)
        self.patch(study.flux, 'MANIFEST', self.manifest)
        self.patch(study, 'TIMED', dict(sana=self.timing_manifest, flux=self.timing_manifest))
        self.patch(study, 'check_runtime', lambda model: None)
        self.embeddings = self.root/'embeddings'
        self.embeddings.mkdir()
        for row in self.rows + self.timed:
            (self.embeddings/(row['filename']+'.pt')).write_bytes(row['id'].encode())
        self.patch(study, 'embedding_hash', lambda model, rows: study.row_hash([
            study.digest(self.embeddings/(r['filename']+'.pt')) for r in rows]))
        self.patch(study.sana, 'encoder_cache_key', lambda row: row['filename'])
        self.archive = study.read(study.ROOT / 'artifacts/data/image_assets.json')['files'][0]['sha256']
        self.patch(study.sana, 'complete_references', lambda rows: self.archive)
        self.patch(study.sana, 'encode_manifest', lambda *args: self.embeddings)
        self.patch(torch.cuda, 'synchronize', lambda: None)
        self.patch(torch.cuda, 'empty_cache', lambda: None)
        self.patch(search_flux_gains, 'exclusive', lambda: None)
        self.stack.enter_context(patch('pilot_deterministic_down.exclusive', lambda: None))

    def patch(self, obj, name, value):
        self.stack.enter_context(patch.object(obj, name, value))

    def make_rows(self, start, count):
        rows = []
        for i in range(start, start + count):
            path = self.root / f'{i}.png'
            Image.new('RGB', (3, 3), (i, i, 0)).save(path)
            rows.append(dict(id=f'fixture:{i}', filename=str(i), seed=i, prompt=str(i), reference_image=str(path)))
        return rows

    def setup_model(self, model, selected=False):
        upstream = study.MODELS[model]
        spec = study.read(upstream.OUT / 'protocol.json')
        if model == 'sana':
            spec = spec['design']
        spec = dict(spec, n=len(self.rows), panel_sha256=study.digest(self.manifest))
        prior = self.root / model / 'upstream'
        self.patch(upstream, 'OUT', prior)
        self.patch(study, 'register', lambda key: (self.rows, spec))
        study.save(prior / 'protocol.json', spec)
        decision = dict(protocol_sha256=study.digest(prior / 'protocol.json'),
                        selected_role='query_FID' if selected else None,
                        gains=[.9375, 1.] if selected else None, holdout_sha256='fixture')
        study.save(prior / 'selection.json', decision)
        def replay(*args):
            upstream.save(prior / 'selection.json', decision, immutable=True)
            return decision
        self.patch(upstream, 'freeze', replay)
        if not selected:
            study.save(prior / 'completion.json', dict(status='not_advanced', n=0,
                selected_role=None, holdout_sha256=decision['holdout_sha256'], protocol_sha256=decision['protocol_sha256'],
                selection_sha256=study.digest(prior / 'selection.json')))
        study.save(study.out(model) / 'implementation.json', {'fixture': True})
        return prior, spec, decision

    def setup_flux(self, selected=False):
        prior, spec, decision = self.setup_model('flux', selected)
        calls = self.calls
        class Campaign(FixtureCampaign):
            def __init__(self, args, design, info, control):
                super().__init__(args, design, info, control)
                study.save(args.output/control/'group_map.json',
                           study.read(study.flux.SEARCH/control/'group_map.json'), immutable=True)

            def image(self, row):
                calls[self.args.output, self.control, row['id']] += 1
                return super().image(row)

        self.patch(study.flux, 'Campaign', Campaign)
        return prior, spec, decision

    def require_bank(self, arm):
        path = study.ROOT / arm['feature_path']
        with np.load(path, allow_pickle=False) as record:
            self.assertEqual(record['ids'].tolist(), [r['id'] for r in self.rows])
            self.assertEqual(hashlib.sha256(record['features'].tobytes()).hexdigest(), arm['feature_array_sha256'])
        self.assertEqual(study.digest(path), arm['feature_sha256'])
        for key in ('config', 'source', 'quality_receipts'):
            self.assertEqual(study.proof(study.ROOT / arm[key]['path']), arm[key])
        self.assertEqual((arm['warmup'], arm['repeats']), (3, 10))
        self.assertEqual([s['seed'] for s in arm['samples']], [r['seed'] for r in self.timed[3:13]])
        self.assertEqual(study.digest(study.ROOT / arm['timing_source']), arm['timing_sha256'])

    def test_gate_requires_real_closure_and_no_final_artifacts(self):
        for model in study.MODELS:
            with self.subTest(model=model):
                prior, spec, decision = self.setup_model(model)
                marker = prior / 'completion.json'
                original = study.read(marker)
                self.assertEqual(study.gate(model, spec, self.timed), (decision, {}))
                for change in (dict(n=5000), dict(status='measured'), dict(new_images=5000), dict(selection_sha256='other')):
                    study.save(marker, dict(original, **change))
                    with self.assertRaises(ValueError):
                        study.gate(model, spec, self.timed)
                study.save(marker, original)
                study.save(prior/'timings'/'source.json', {})
                with self.assertRaises(ValueError):
                    study.gate(model, spec, self.timed)
                marker.unlink()
                with self.assertRaises(FileNotFoundError):
                    study.gate(model, spec, self.timed)

    def test_closed_flux_receipts_replay_and_reject_tampering(self):
        self.setup_flux()
        with self.assertRaises(FileNotFoundError):
            study.verify('flux')
        result = study.run('flux', True)
        self.assertEqual((result['status'], result['new_images']), ('measured', 2*len(self.rows)))
        self.assertEqual(set(result['roles']), {'custom_unit', 'official'})
        self.assertNotEqual(result['roles']['custom_unit']['physical'], result['roles']['official']['physical'])
        for arm in result['roles'].values():
            self.require_bank(arm)
        self.assertEqual(set(self.calls.values()), {1})
        with patch.object(study, 'generate', side_effect=AssertionError('regenerated published controls')):
            self.assertEqual(study.verify('flux'), result)
            arm = result['roles']['official']
            score = study.ROOT / arm['source']['path']
            clock = study.ROOT / arm['timing_source']
            quality = study.ROOT / arm['quality_receipts']['path']
            cfg = study.ROOT / arm['config']['path']
            def corrupt_clock():
                content = study.read(clock)
                samples = content['raw']['baseline']['samples']
                samples[0]['seed'] = samples[1]['seed']
                study.save(clock, content)
            cases = [
                (clock, corrupt_clock),
                (score, lambda: study.save(score, dict(study.read(score), fid=1000.))),
                (cfg, lambda: study.save(cfg, dict(study.read(cfg), control='custom'))),
                (quality, lambda: quality.write_text(quality.read_text()+quality.read_text().splitlines(True)[0])),
                (quality, lambda: quality.write_text('\n'.join(json.dumps(dict(json.loads(line), seed=-1))
                                                               for line in quality.read_text().splitlines())+'\n')),
                (score.parent/'images/0.png', lambda: (score.parent/'images/0.png').unlink()),
                (Path(self.rows[0]['reference_image']), lambda: Path(self.rows[0]['reference_image']).write_bytes(b'changed')),
                (clock, clock.unlink)]
            for path, change in cases:
                with self.subTest(changed=path.name):
                    original = path.read_bytes()
                    change()
                    try:
                        with self.assertRaises((ValueError, FileNotFoundError)):
                            study.verify('flux')
                    finally:
                        path.write_bytes(original)
            bank = study.ROOT/arm['feature_path']
            original_bank, original_score = bank.read_bytes(), score.read_bytes()
            with np.load(bank, allow_pickle=False) as record:
                arrays = {k:record[k] for k in record.files}
            arrays['ids'] = arrays['ids'][::-1]
            np.savez(bank, **arrays)
            study.save(score, dict(study.read(score), features_sha256=study.digest(bank)))
            with self.assertRaisesRegex(ValueError, 'rows or extraction policy'):
                study.verify('flux')
            bank.write_bytes(original_bank)
            score.write_bytes(original_score)
            self.assertEqual(study.verify('flux'), result)

    def flux_prior(self, include_official):
        prior, spec, decision = self.setup_flux(selected=True)
        design = dict(steps=4, text_length=256, guidance=0., resolution=1024, device='NVIDIA GeForce RTX 5090',
                      final_manifest_sha256=study.digest(self.manifest), reference_archive_sha256=self.archive,
                      embedding_sha256=study.embedding_hash('flux', self.rows), driver_sha256=study.digest(Path(study.flux.__file__)),
                      protocol_sha256=decision['protocol_sha256'], selection_sha256=study.digest(prior/'selection.json'),
                      feature_policy=spec['feature_policy'], source=study.read(study.flux.SEARCH/'design.json')['source'])
        study.save(prior/'design.json', design)
        scores, clocks, dirs = {}, {}, {}
        for kind, roles in [('custom', ['custom_unit', 'selected']), ('official', ['official'] if include_official else [])]:
            if not roles:
                continue
            exp = study.flux.Campaign(SimpleNamespace(output=prior, model='schnell'), design, design['source'], kind)
            for role in roles:
                _, gains = study.role_info('flux', role, decision)
                scores[role] = exp.score('final5000', self.rows, gains)
                dirs[role] = str(study.arm_folder('flux', prior, kind, gains).relative_to(prior))
            raw = exp.benchmark(self.timed, decision['gains'] if kind == 'custom' else study.BASE)
            study.save(prior/'timings'/(kind+'.json'), dict(design_sha256=study.digest(prior/'design.json'), raw=raw))
            for role in roles:
                clocks[role] = raw['chosen' if role == 'selected' else 'baseline']
        lineage = dict(selection_sha256=design['selection_sha256'], design_sha256=study.digest(prior/'design.json'))
        study.save(prior/'confirmation.json', dict(n=len(self.rows), scores=scores, selected_role=decision['selected_role'],
            gains=decision['gains'], arm_directories=dirs, reference_sha256=study.digest(study.ref_path('flux', prior)), **lineage))
        study.save(prior/'latency.json', dict(measurements=clocks, **lineage))
        marker = prior/'completion.json'
        study.save(marker, dict(status='measured', n=len(self.rows), selected_role=decision['selected_role'],
            selection_sha256=design['selection_sha256'], confirmation_sha256=study.digest(prior/'confirmation.json'),
            latency_sha256=study.digest(prior/'latency.json')))
        self.assertEqual(study.gate('flux', spec, self.timed), (decision, scores))
        original = marker.read_bytes()
        study.save(marker, dict(study.read(marker), latency_sha256='other'))
        with self.assertRaises(ValueError):
            study.gate('flux', spec, self.timed)
        marker.write_bytes(original)
        report_path = prior/'confirmation.json'
        valid = report_path.read_bytes()
        report = study.read(report_path)
        report['scores']['selected']['count'] -= 1
        study.save(report_path, report)
        study.save(marker, dict(study.read(marker), confirmation_sha256=study.digest(report_path)))
        with self.assertRaises(ValueError):
            study.gate('flux', spec, self.timed)
        report_path.write_bytes(valid)
        marker.write_bytes(original)
        return prior, scores

    def test_inherited_flux_source_needs_zero_new_images(self):
        prior, scores = self.flux_prior(include_official=True)
        count = self.calls.copy()
        with patch.object(study, 'generate', side_effect=AssertionError('regenerated existing prior')):
            result = study.run('flux', True)
            self.assertEqual((result['status'], result['new_images']), ('inherited', 0))
            self.assertEqual(set(result['roles']), set(scores))
            self.assertEqual(result['roles']['selected']['timing_arm'], 'chosen')
            self.assertFalse((study.out('flux')/'design.json').exists())
            for role, arm in result['roles'].items():
                self.assertEqual(arm['fid'], scores[role]['fid'])
                self.assertEqual(study.ROOT / arm['source_study'], prior)
                self.require_bank(arm)
            self.assertEqual(study.verify('flux'), result)
            self.assertEqual(self.calls, count)
            (study.out('flux')/'timings').mkdir()
            with self.assertRaises(ValueError):
                study.verify('flux')

    def test_partial_flux_prior_generates_only_official(self):
        prior, scores = self.flux_prior(include_official=False)
        start = self.calls.copy()
        result = study.run('flux', True)
        self.assertEqual((result['generated_roles'], result['new_images']), (['official'], len(self.rows)))
        self.assertEqual(set(result['roles']), set(scores) | {'official'})
        self.assertEqual({(root, kind) for root, kind, _ in self.calls-start}, {(study.out('flux'), 'official')})
        self.assertEqual(result['roles']['custom_unit']['reference']['array_sha256'],
                         result['roles']['official']['reference']['array_sha256'])
        self.assertEqual(study.verify('flux'), result)
        self.assertEqual(study.ROOT / result['roles']['selected']['source_study'], prior)

    def test_unreported_prior_control_with_partial_outputs_cannot_be_regenerated(self):
        for model in study.MODELS:
            with self.subTest(model=model):
                prior, spec, decision = self.setup_model(model, selected=True)
                previous = {'selected': {'count': len(self.rows), 'fid': 1.}}
                selection = study.digest(prior/'selection.json')
                kind, gains = study.role_info(model, 'selected', decision)
                design = dict(selection_sha256=selection, configurations={'selected': dict(source=kind, gains=gains)})
                study.save(prior/'design.json', design)
                lineage = dict(selection_sha256=selection, design_sha256=study.digest(prior/'design.json'))
                destination = study.arm_folder(model, prior, kind, gains)
                study.save(prior/'confirmation.json', dict(n=len(self.rows), scores=previous,
                    selected_role=decision['selected_role'], gains=gains, arm_directories={
                        'selected': str(destination.relative_to(prior))}, **lineage))
                study.save(prior/'latency.json', dict(measurements={'selected': {}}, **lineage))
                study.save(prior/'completion.json', dict(status='measured', n=len(self.rows), selected_role=decision['selected_role'],
                    selection_sha256=selection, protocol_sha256=decision['protocol_sha256'],
                    latency_sha256=study.digest(prior/'latency.json'), confirmation_sha256=study.digest(prior/'confirmation.json')))
                self.assertEqual(study.gate(model, spec, self.timed), (decision, previous))
                missing_kind, unit = study.role_info(model, study.CONTROLS[model][-1], decision)
                folder = study.arm_folder(model, prior, missing_kind, unit)
                (folder/'images').mkdir(parents=True)
                Image.new('RGB', (3, 3)).save(folder/'images/0.png')
                with patch.object(study, 'generate', side_effect=AssertionError('regenerated unreported prior control')):
                    with self.assertRaises(ValueError):
                        study.run(model, True)
                self.assertFalse((study.out(model)/'design.json').exists())

    def setup_sana(self, selected=False, stop_at=None):
        prior, spec, decision = self.setup_model('sana', selected=selected)
        calls = self.calls
        class Experiment(search_gains.Experiment):
            def __init__(self, model, output, source):
                self.model, self.output, self.resolution, self.steps = model, output, 1024, 20
                self.layers = study.read(study.sana.PARENT.parent/'direct_fid_v1/source.json')['layers']
                self.pipe, self.evaluator, self.feature_policy = self, Evaluator(), spec['feature_policy']
                if output.name == 'bf16':
                    study.save(output/'source.json', dict(model=model, execution_kind='bf16',
                        source_config_sha256=spec['bf16_source_sha256'], feature_policy=self.feature_policy,
                        generator_sha256=study.digest(Path(study.sana.__file__))), immutable=True)
                    return
                cfg = spec['source_configurations'][output.name]
                study.save(output/'source.json', dict(model=model, source=str(source.resolve()), resolution=1024, steps=20,
                    config_sha256=cfg['config_sha256'], state_fingerprint=cfg['state_fingerprint'], feature_policy=self.feature_policy,
                    layers=self.layers, generator_sha256=study.digest(Path(search_gains.__file__))), immutable=True)

            def set_gains(self, gains):
                self.gains = tuple(gains)

        def render(pipe, model, row, resolution, steps):
            if stop_at == [pipe.output.name, row['seed']]:
                raise RuntimeError('fixture interrupt')
            calls[pipe.output.name, row['id']] += 1
            return Image.new('RGB', (3, 3), (row['seed']+(pipe.output.name=='i3'), 0, 0))

        self.patch(study.sana, 'Experiment', Experiment)
        self.patch(study.sana, 'BF16Experiment', lambda output, config: Experiment('sana', output, None))
        self.patch(search_gains, 'generate_one', render)
        self.stack.enter_context(patch('pilot_deterministic_down.generate_one', render))
        return prior, spec, decision

    def test_inherited_sana_collects_native_and_bf16_raw_timings(self):
        prior, spec, decision = self.setup_sana(selected=True)
        spec['groups'] = 4
        self.patch(study.sana, 'exclusive', lambda: None)
        self.patch(torch.cuda, 'get_device_capability', lambda: (12, 0))
        self.patch(torch.cuda, 'get_device_name', lambda: 'NVIDIA GeForce RTX 5090')
        study.sana.run(self.rows, spec, decision, self.timed)
        count = self.calls.copy()
        with patch.object(study, 'generate', side_effect=AssertionError('unexpected SANA generation')):
            result = study.run('sana', True)
            self.assertEqual((result['status'], result['new_images']), ('inherited', 0))
            self.assertEqual(set(result['roles']), {'selected', 'svd', 'i3', 'bf16'})
            self.assertEqual(result['roles']['bf16']['physical']['bf16_source_sha256'], spec['bf16_source_sha256'])
            for arm in result['roles'].values():
                self.require_bank(arm)
                self.assertEqual(study.ROOT/arm['source_study'], prior)
            self.assertEqual(study.verify('sana'), result)
            self.assertEqual(self.calls, count)

    def test_interrupted_sana_resumes_incomplete_images_and_skips_complete_arm(self):
        interruption = ['i3', 2]
        self.setup_sana(stop_at=interruption)
        with self.assertRaisesRegex(RuntimeError, 'fixture interrupt'):
            study.run('sana', True)
        self.assertFalse((study.out('sana')/'completion.json').exists())
        self.assertEqual(sum(self.calls.values()), len(self.rows)+13+2)
        interruption.clear()
        result = study.run('sana', True)
        self.assertEqual(set(self.calls.values()), {1})
        self.assertEqual(sum(self.calls.values()), 2*(len(self.rows)+13))
        self.assertEqual((result['new_images'], set(result['roles'])), (2*len(self.rows), {'svd','i3'}))
        for arm in result['roles'].values():
            self.require_bank(arm)
        with patch.object(study, 'generate', side_effect=AssertionError('regenerated complete SANA banks')):
            self.assertEqual(study.verify('sana'), result)


if __name__ == '__main__':
    unittest.main()
