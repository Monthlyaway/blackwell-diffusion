"""CPU-only evidence-reader tests for the independent four-arm FLUX.1-schnell panel."""
import csv
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import flux_terminal_confirm as confirm
import flux_terminal_panel as panel
import plot_fid_latency as plot
import plot_flux_terminal400 as reader
from compare_flux_supervisors import label, row_hash
from plot_deployment_summary import draw, panel_rows
from search_flux_gains import optimize, save


class FrozenReplay(TestCase):
    def test_reader_replays_both_sources_without_creating_or_rewriting_receipts(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'ordinary.json'
            data = {'stage':'ordinary'}
            save(path, data)
            before = path.stat().st_mtime_ns
            calls = []

            def fit_replay(stage):
                calls.append(('fit',stage))
                reader.fit.save(path, data, immutable=True)
                with self.assertRaises(ValueError):
                    reader.fit.save(path, {'stage':'suffix'}, immutable=True)

            def confirm_replay(stage):
                calls.append(('confirm',stage))
                reader.confirm.save(path, data, immutable=True)
                with self.assertRaises(ValueError):
                    reader.panel.save(Path(tmp)/'absent.json', data, immutable=True)

            with patch.object(reader.fit, 'execute', fit_replay), patch.object(reader.confirm, 'run', confirm_replay):
                reader.verify_sources()
            self.assertEqual(calls, [('fit','verify'),('confirm','verify')])
            self.assertEqual(list(Path(tmp).iterdir()), [path])
            self.assertEqual((path.stat().st_mtime_ns, plot.read(path)), (before,data))


def signature(value):
    return hashlib.sha256(value.encode()).hexdigest()


class TerminalPanel(TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.tmp = Path(stack.enter_context(TemporaryDirectory()))
        self.root = self.tmp/'terminal_gain_fid_v1'
        self.manifest = self.tmp/'confirm400.json'
        stack.enter_context(patch.object(plot, 'ROOT', self.tmp))
        stack.enter_context(patch.object(panel, 'OUT', self.root))
        stack.enter_context(patch.object(panel, 'PARENT', self.tmp/'parent'))
        stack.enter_context(patch.object(panel, 'CONFIRM', self.manifest))
        self.verify = stack.enter_context(patch.object(reader, 'verify_sources'))
        self.rows = [dict(id=f'id{i}', filename=f'im{i}', prompt=f'prompt{i}', category=str(i%10), seed=i)
                     for i in range(400)]
        self.arms = list(panel.ROLES)

    def read_panel(self):
        points, intervals, pending, rejected = [], [], [], []
        self.evidence = reader.collect(plot, points, intervals, pending, rejected)
        return points, intervals, pending, rejected

    def selection(self, unit=False):
        save(self.manifest, self.rows)
        search = signature('search')
        self.group_hash = confirm.objhash(confirm.groups(self.rows).tolist())
        self.scoring = dict(mode='clean', tf32=False, device='cuda', batch_size=8,
                            weights=signature('weights'), extractor_sha256=signature('extractor'))
        self.spec = dict(model='FLUX.1-schnell', steps=4, resolution=1024, batch_size=1, unit=list(panel.BASE),
                         attention_groups=152, feed_forward_groups=152, static_winner=[.96875, 1.],
                         counts=dict(search=128, confirm=400), physical_roles=self.arms,
                         manifest_sha256=dict(search=search, confirm=plot.digest(self.manifest)),
                         ordered_rows_sha256=dict(search=signature('order'), confirm=row_hash(self.rows)),
                         confirm_groups_sha256=self.group_hash, confirm_reference_sha256=signature('reference'),
                         generation_tf32=dict(matmul=False, cudnn=True),
                         feature_policy=dict(mode='clean', tf32=False, extractor_sha256=self.scoring['weights']))
        save(self.root/'protocol.json', self.spec)
        proto = plot.digest(self.root/'protocol.json')
        self.source = dict(custom=dict(state_fingerprint=signature('svd')),
                           official=dict(native_checkpoint_sha256=signature('official checkpoint')))
        save(panel.PARENT/'design.json', dict(source=self.source))
        fit = self.root/'fit'
        save(fit/'implementation.json', dict(protocol_sha256=proto))
        save(fit/'execution.json', dict(scope='terminal last of four', model='schnell', control='custom'))
        winner = panel.BASE if unit else (.9375, 1.)
        def score(p):
            return dict(gains=list(p), fid=70+sum((a-b)**2 for a,b in zip(p,winner)),
                        physical=signature(label(p)), features_sha256=signature('features '+label(p)))
        def freeze(i, data):
            save(fit/'rounds'/f'{i}.json', data)
        selected, scores = optimize(score, 2, .0625, freeze)
        npoints = len(scores)
        ops = dict(capture=128, unit=128, recorded=128, probe=128*(npoints-1), score=npoints+1)
        cost = dict(completed_operations=ops, completed_wall_seconds_by_operation=ops, unresolved_attempts=[],
                    fresh_whole_trajectories=128, ordinary_denoiser_calls=512,
                    additional_denoiser_calls=ops['unit']+ops['probe'], vae_decodes=384+ops['probe'],
                    search_objective_images=128*npoints, audit_images=256, scoring_wall_seconds=ops['score'],
                    generation_wall_seconds=384+ops['probe'], fit_elapsed_seconds_including_io_and_restart_gaps=2050.,
                    committed_objective_images=128*npoints, committed_repeat_images=128)
        fids = {label(s['gains']):s['fid'] for s in scores}
        packed = {label(s['gains']):s['physical'] for s in scores}
        self.fit = dict(n=128, selected=selected, fid=fids, physical=packed, cost=cost,
                        points={label(s['gains']):s['gains'] for s in scores},
                        features_sha256={label(s['gains']):s['features_sha256'] for s in scores},
                        realized_search_scores=scores, source_trace=[plot.read(fit/'rounds'/f'{i}.json') for i in range(2)],
                        source_trace_sha256=[plot.digest(fit/'rounds'/f'{i}.json') for i in range(2)],
                        run=plot.digest(fit/'execution.json'), protocol_sha256=proto, manifest_sha256=search,
                        implementation_sha256=plot.digest(fit/'implementation.json'), repeat={},
                        matched_selected_minus_unit=fids[label(selected)]-fids[label(panel.BASE)])
        save(fit/'selection.json', self.fit)
        binding = dict(protocol_sha256=proto, fit_implementation_sha256=self.fit['implementation_sha256'],
                       manifest_sha256=plot.digest(self.manifest), ordered_rows_sha256=row_hash(self.rows),
                       reference_sha256=self.spec['confirm_reference_sha256'], delete_groups=self.group_hash,
                       source_sha256={}, scoring=self.scoring, roles=self.arms)
        save(self.root/'confirm_implementation.json', binding)
        self.decision = dict(advance=not unit, selected=selected, static=self.spec['static_winner'],
                             physical=packed[label(selected)], search_fid=fids[label(selected)],
                             fit_selection_sha256=plot.digest(fit/'selection.json'),
                             implementation_sha256=plot.digest(self.root/'confirm_implementation.json'))
        save(self.root/'confirm_selection.json', self.decision)
        if unit:
            save(self.root/'completion.json', dict(status='closed_unit', n=0, advance=False,
                 confirm_selection_sha256=plot.digest(self.root/'confirm_selection.json')))

    def measured(self):
        self.selection()
        folder = self.root/'ordinary'
        packed = dict(unit=self.fit['physical'][label(panel.BASE)], terminal=self.decision['physical'],
                      static=signature('static'), official=signature('official'))
        calls = dict(unit=[1]*4, terminal=['unit']*3+['winner'], static=['static']*4, official=['official']*4)
        ex = dict(selection_sha256=plot.digest(self.root/'confirm_selection.json'), protocol_sha256=self.fit['protocol_sha256'],
                  ordered_rows_sha256=row_hash(self.rows), reference_sha256=self.spec['confirm_reference_sha256'],
                  manifest_sha256=plot.digest(self.manifest), scorer=self.scoring, generation_tf32=self.spec['generation_tf32'],
                  arms=self.arms, calls=calls, physical=packed, gpu='NVIDIA GeForce RTX 5090', cuda_capability=[12,0],
                  checkpoint_sha256=self.source['official']['native_checkpoint_sha256'],
                  svd_fingerprint=self.source['custom']['state_fingerprint'], embeddings_sha256=signature('embeddings'))
        save(folder/'execution.json', ex)
        run = plot.digest(folder/'execution.json')
        times = dict(unit=.50, terminal=.51, static=.54, official=.50)
        clock = dict(run=run, warmup=3, timed=10, order=confirm.timing_order(self.rows,self.arms), median_seconds=times,
                     samples={a:[dict(id=r['id'], seed=r['seed'], seconds=times[a]) for r in self.rows[3:13]] for a in self.arms})
        save(folder/'latency.json', clock)
        hashes = {}
        for arm in ['reference', *self.arms]:
            path = folder/'features'/(arm+'.npz')
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(arm.encode())
            hashes[arm] = plot.digest(path)
        fid = dict(unit=40., terminal=38., static=39., official=42.)
        scores = {a:dict(fid=v, mean_squared_distance=v, covariance_distance=0., generated_trace=0.,
                         reference_trace=0., cross_root_trace=0.) for a,v in fid.items()}
        contrasts = {}
        for control in ('unit','static','official'):
            delta = fid['terminal']-fid[control]
            full = dict(candidate=scores['terminal'], original=scores[control],
                        delta=dict(fid=delta, mean_squared_distance=delta, covariance_distance=0.))
            intervals = {k:dict(delete_group_se=0., approximate_t95=[v,v]) for k,v in full['delta'].items()}
            contrasts['terminal_minus_'+control] = dict(full=full, leave_group_out=[full]*10, intervals=intervals)
        report = dict(stage='ordinary', n=400, run=run, feature_sha256=hashes, scores=scores, contrasts=contrasts,
                      groups_sha256=self.group_hash, median_seconds=times, physical=packed, roles=self.decision,
                      ordered_receipts_sha256=signature('receipts'), order_sha256=signature('row arms'),
                      latency_sha256=plot.digest(folder/'latency.json'), advance=True, new_full_images=1600)
        save(self.root/'confirmation.json', report)
        save(self.root/'completion.json', dict(status='measured', n=400, advance=True,
             fit_selection_sha256=self.decision['fit_selection_sha256'], confirm_selection_sha256=ex['selection_sha256'],
             confirmation_sha256=plot.digest(self.root/'confirmation.json'), latency_sha256=report['latency_sha256']))

    def test_pending_even_with_partial_ordinary(self):
        save(self.root/'ordinary/execution.json', {})
        points, terms, pending, rejected = self.read_panel()
        self.assertEqual((points,terms,rejected), ([],[],[]))
        self.assertEqual(pending[0]['missing'], [plot.rel(self.root/'completion.json')])
        self.verify.assert_not_called()

    def test_closed_unit_has_no_ordinary_points(self):
        self.selection(unit=True)
        points, terms, pending, rejected = self.read_panel()
        self.assertEqual((points,terms,pending), ([],[],[]))
        self.assertEqual([r['status'] for r in rejected], ['closed_unit'])
        self.verify.assert_called_once()

    def test_measured_coordinates_and_paired_intervals(self):
        self.measured()
        points, terms, pending, rejected = self.read_panel()
        self.verify.assert_called_once()
        self.assertEqual((pending,rejected), ([],[]))
        self.assertEqual({p['method'] for p in points}, set(self.arms))
        self.assertTrue(all((p['model'],p['count'],p['steps'],p['calls'])==('flux',400,4,10) for p in points))
        self.assertEqual({p['timing_source'] for p in points}, {plot.rel(self.root/'ordinary/latency.json')})
        self.assertEqual({p['score_source'] for p in points}, {plot.rel(self.root/'confirmation.json')})
        terminal = next(p for p in points if p['method']=='terminal')
        self.assertEqual((terminal['fid'], terminal['seconds']), (38.,.51))
        self.assertEqual(self.evidence['search_fid'],self.decision['search_fid'])
        self.assertEqual(self.evidence['fit_cost'], self.fit['cost'])
        self.assertEqual(self.evidence['new_full_images'],1600)
        params = json.loads(terminal['parameters_json'])
        self.assertEqual((params['gains'],params['calls'],params['physical']),
                         (self.decision['selected'],['unit']*3+['winner'],self.decision['physical']))
        self.assertEqual({(t['baseline'], t['difference']) for t in terms}, {('unit',-2.),('static',-1.),('official',-4.)})
        self.assertEqual([t['baseline'] for t in terms if t['primary']], ['static'])
        for term in terms:
            self.assertEqual(term['approximate_t95'], [term['difference']]*2)
            self.assertEqual((term['groups'],term['group_hash']), (10,self.group_hash))

    def test_reject_changed_ordinary_features(self):
        self.measured()
        (self.root/'ordinary/features/static.npz').write_bytes(b'different features')
        with self.assertRaises(ValueError):
            self.read_panel()

    def test_reject_closed_selection_with_an_ordinary_directory(self):
        self.selection(unit=True)
        (self.root/'ordinary').mkdir()
        with self.assertRaises(ValueError):
            self.read_panel()

    def test_reject_wrong_scope_even_with_consistent_hashes(self):
        self.measured()
        exfile = self.root/'ordinary/execution.json'
        execution = plot.read(exfile)
        execution['calls']['terminal'] = ['winner']*4
        save(exfile, execution)
        run = plot.digest(exfile)
        timing = self.root/'ordinary/latency.json'
        save(timing, dict(plot.read(timing), run=run))
        report = self.root/'confirmation.json'
        save(report, dict(plot.read(report), run=run, latency_sha256=plot.digest(timing)))
        done = self.root/'completion.json'
        save(done, dict(plot.read(done), confirmation_sha256=plot.digest(report), latency_sha256=plot.digest(timing)))
        with self.assertRaises(ValueError):
            self.read_panel()

    def test_reject_stale_selection(self):
        self.measured()
        path = self.root/'fit/selection.json'
        save(path, dict(plot.read(path), selected=[1.,1.]))
        with self.assertRaises(ValueError):
            self.read_panel()

    def test_reject_changed_fid_even_with_fresh_completion_digest(self):
        self.measured()
        path = self.root/'confirmation.json'
        report = plot.read(path)
        report['scores']['terminal']['fid'] = 37.1
        save(path, report)
        done = self.root/'completion.json'
        save(done, dict(plot.read(done), confirmation_sha256=plot.digest(path)))
        with self.assertRaises(ValueError):
            self.read_panel()

    def test_reject_changed_timing_sample_even_with_fresh_receipts(self):
        self.measured()
        path = self.root/'ordinary/latency.json'
        clock = plot.read(path)
        clock['samples']['unit'][1]['seed'] += 1
        save(path, clock)
        report = self.root/'confirmation.json'
        save(report, dict(plot.read(report), latency_sha256=plot.digest(path)))
        done = self.root/'completion.json'
        save(done, dict(plot.read(done), confirmation_sha256=plot.digest(report), latency_sha256=plot.digest(path)))
        with self.assertRaises(ValueError):
            self.read_panel()

    def test_interim_priority_requires_four_arms_and_yields_to_common_final(self):
        self.measured()
        points, _, _, _ = self.read_panel()
        old = dict(points[0], protocol='verification', count=2000)
        self.assertEqual(panel_rows([old, *points[:-1]], 'flux'), [old])
        self.assertEqual(panel_rows([old, *points], 'flux'), points)
        for protocol in ('unified_native5000', 'fresh_final5000'):
            with self.subTest(protocol=protocol):
                final = dict(old, protocol=protocol, count=5000)
                self.assertEqual(panel_rows([old, *points, final], 'flux'), [final])

    def test_render_only_temporary_fixture_and_export_ordinary_sources(self):
        self.measured()
        points, terms, _, _ = self.read_panel()
        plot.render(points, terms, self.tmp)
        draw(points, self.tmp, plot.STYLE)
        for name in ('fid_latency','fid_latency_main'):
            for suffix in ('png','pdf'):
                self.assertGreater((self.tmp/f'{name}.{suffix}').stat().st_size, 1000)
        with (self.tmp/'fid_latency_main.csv').open() as stream:
            exported = list(csv.DictReader(stream))
        self.assertEqual({(r['method'],r['protocol']) for r in exported}, {(a,reader.PANEL) for a in self.arms})
        for row in exported:
            for source,sha in [('timing_source','timing_sha256'),('score_source','score_sha256'),
                               ('selection_source','selection_sha256'),('feature_path','feature_sha256')]:
                self.assertEqual(row[sha], plot.digest(self.tmp/row[source]))


if __name__ == '__main__':
    main()
