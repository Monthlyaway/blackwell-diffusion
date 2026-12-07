"""Exercise the midpoint FID reporting path with sealed, temporary CPU populations."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import plot_fid_latency as plot
import plot_sana_midpoint as reader
import sana_midpoint_image_fid as study
from pixart_scope_baselines400 import timing_order
from test_plot_sana_cfg_image import gaussian_fid
from test_plot_sana_public_heads import seal, write_json


class MidpointReportTests(unittest.TestCase):
    def setUp(self):
        self.spec = plot.read(study.OUT / 'protocol.json')
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.enterContext(patch.object(plot, 'ROOT', self.base))
        self.enterContext(patch.object(plot, 'RESULTS', self.base / 'results'))
        self.root = plot.RESULTS / 'sana/midpoint_history_image_fid_v1'
        self.metrics = SimpleNamespace(fid=lambda a, b: gaussian_fid(a[1], b[1]))
        self.rows, self.pairs, self.pending = [], [], []

    def collect(self):
        return reader.collect(plot, self.metrics, self.rows, self.pairs, self.pending)

    def cohort(self, name, path):
        rows = [dict(id=f'{name}-{i}', seed=100+i, filename=f'{name}-{i}', category=str(i%10)) for i in range(400)]
        self.spec[name].update(
            manifest_sha256=write_json(path, rows), ordered_rows_sha256=study.objhash(rows),
            groups_sha256=study.objhash(study.study.groups(rows).tolist()),
            references_sha256=study.objhash(['reference-'+r['id'] for r in rows]),
        )
        write_json(self.root / (name+'_embeddings.json'), dict(
            cohort=name, rows=self.spec[name]['ordered_rows_sha256'], ordered_embeddings_sha256=name+'-embedding',
        ))
        return rows

    def phase(self, stage, rows, roles, fids, *, banks=None, selection=None, wrong_seed=False):
        cohort = 'search' if stage in study.PASSES else 'confirm'
        info = self.spec[cohort]
        folder = self.root / stage
        arms = list(roles)
        order = study.objhash(study.head.orders(rows, arms, 'masked-kv/'+stage))
        execution = dict(protocol=self.protocol, stage=stage, roles=roles, selection=selection,
                         ordered_rows_sha256=info['ordered_rows_sha256'], embeddings=cohort+'-embedding',
                         references=info['references_sha256'], order_sha256=order, scorer=self.spec['scorer'])
        run = write_json(folder / 'execution.json', execution)
        features = {}
        for arm in ['reference', *arms]:
            if banks is None:
                features[arm] = study.objhash([run, arm])
                continue
            path = folder / 'features' / (arm+'.npz')
            path.parent.mkdir(exist_ok=True)
            provenance = dict(self.spec['scorer'], run=run, source=arm, ordered_receipts_sha256='ordered',
                              image_hashes=[arm+'-'+r['id'] for r in rows])
            np.savez_compressed(path, ids=[r['id'] for r in rows], features=banks[arm],
                                provenance=json.dumps(provenance))
            features[arm] = plot.digest(path)
        calls = dict(n=len(arms)*len(rows), sessions=1, observations_sha256=study.objhash(run),
                     processes=[['boot', 10+[*study.PASSES,'confirm'].index(stage), 100]],
                     trace={a:study.solver.expected_trace(self.spec, role) for a, role in roles.items()})
        timing = None
        if stage == 'confirm':
            sec = dict(zip(arms, [1., 1.05, 1.8, 1.9], strict=True))
            samples = {a:[dict(id=r['id'], seed=r['seed'], seconds=s) for r in rows[3:13]] for a,s in sec.items()}
            if wrong_seed:
                samples['native_stock'][0]['seed'] += 1
            raw = dict(run=run, warmup=3, timed=10, order=timing_order(rows,arms),
                       median_seconds=sec, samples=samples)
            timing = dict(median_seconds=sec, latency_sha256=write_json(folder / 'latency.json', raw))
        ordinary = dict(run=run, n=len(rows), order_sha256=order, ordered_receipts_sha256='ordered',
                        feature_sha256=features, scores={a:{'fid':f} for a,f in fids.items()})
        receipt = dict(run=run, ordinary=ordinary, independent_fid=fids, calls=calls, timing=timing)
        return write_json(folder / 'completion.json', receipt), receipt

    def fixture(self, *, winner='stock', wrong_seed=False):
        search = self.cohort('search', self.base / self.spec['search']['manifest'])
        heldout = self.cohort('confirm', plot.RESULTS / 'sana/public_cfg_image_fid_v1/confirm400.json')
        self.spec['order_hashes'] = {p:study.objhash(study.head.orders(search,list(study.ARMS),'masked-kv/'+p))
                                     for p in study.PASSES}
        self.protocol = write_json(self.root / 'protocol.json', self.spec)
        self.enterContext(patch.object(reader, 'SPEC_SHA', self.protocol))
        self.enterContext(patch.object(study.study, 'fid_terms', side_effect=lambda a,b:{'fid':gaussian_fid(a,b)}))
        reference = np.linspace(-1,1,len(search)).reshape(-1,1)
        shifts = [1.,2.,3.] if winner == 'stock' else [3.,2.,1.]
        passes = {p:dict(reference=reference, **{
            a:reference+shift+.15*i for a,shift in zip(study.ARMS,shifts,strict=True)
        }) for i,p in enumerate(study.PASSES)}
        choice = study.search_stats(passes, study.study.groups(search))
        sessions = {p:self.phase(p, search, study.roles_for(p), choice['fids'][p])[0] for p in study.PASSES}
        nonstock = choice['nonstock']
        choice.update(protocol=self.protocol, sessions=sessions, winner_schedule=self.spec['schedules'][winner],
                      nonstock_schedule=self.spec['schedules'][nonstock], prompts=len(search), fresh_images=2400)
        selection = write_json(self.root / 'selection.json', choice)
        roles = study.roles_for('confirm', nonstock)
        labels = study.study.groups(heldout)
        banks = {}
        for arm,shift,slope in zip(['reference',*roles], [0,5,3,4,3], [0,.30,.05,.13,-.02], strict=True):
            features = np.zeros((len(heldout),2048),dtype=np.float32)
            features[:,0] = np.linspace(-1,1,len(heldout))+shift+slope*labels
            banks[arm] = features
        report = study.cfg.confirm_stats(banks,labels)
        holdout,rec = self.phase('confirm', heldout, roles, report['fids'], banks=banks, selection=selection,
                                 wrong_seed=wrong_seed)
        sec = rec['timing']['median_seconds']
        report.update(n=400, roles=roles, winner=winner, nonstock=nonstock,
                      native_winner_minus_stock=(report['contrasts']['native_selected_minus_stock']
                                                 if winner != 'stock' else study.head.confidence(0.,[0.]*10)),
                      timing=rec['timing'], timing_ratio={b:sec[b+'_selected']/sec[b+'_stock'] for b in ('native','bf16')},
                      native_speedup={s:sec['bf16_'+s]/sec['native_'+s] for s in ('stock','selected')},
                      protocol=self.protocol, selection=selection, holdout=holdout, features=rec['ordinary']['feature_sha256'])
        confirmation = write_json(self.root / 'confirmation.json', report)
        write_json(self.root / 'completion.json', dict(status='measured', n=400, new_search_images=2400,
                   new_confirmation_images=1600, confirmation=confirmation, selection=selection,
                   holdout=holdout, latency=rec['timing']['latency_sha256']))
        seal(self.root)
        return report

    def test_pending_only_for_registered_unsealed_measurements(self):
        self.assertIsNone(self.collect())
        self.assertEqual(self.pending, [])
        write_json(self.root / 'protocol.json', self.spec)
        write_json(self.root / 'confirmation.json', {'unfinished':True})
        with patch.object(plot, 'read', side_effect=AssertionError('read an unsealed study')):
            self.assertIsNone(self.collect())
        self.assertEqual(self.pending, [dict(model='sana', study=self.root.name,
                                            missing=[plot.rel(self.root/'verified.sha256')])])
        self.assertEqual((self.rows,self.pairs,reader.markdown(None)), ([],[],[]))

    def test_stock_winner_still_has_four_ordinary_deployments_and_paired_interaction(self):
        report = self.fixture()
        evidence = self.collect()
        self.assertEqual(self.pending, [])
        self.assertEqual(evidence['search_rank'], ['stock','fd','mse'])
        self.assertEqual((evidence['global_winner'],evidence['confirmed_nonstock']), ('stock','fd'))
        self.assertEqual(evidence['native_winner_minus_stock']['value'], 0.)
        self.assertEqual(evidence['native_winner_minus_stock']['t95'], [0.,0.])
        self.assertEqual([r['method'] for r in self.rows], list(study.cfg.CONFIRM))
        self.assertEqual([r['native_projection_count'] for r in self.rows], [160,160,0,0])
        self.assertEqual({(r['count'],r['steps'],r['calls'],r['total_projection_count']) for r in self.rows},
                         {(400,20,10,200)})
        self.assertEqual({r['timing_sha256'] for r in self.rows}, {report['timing']['latency_sha256']})
        for row in self.rows:
            arm = row['method']
            self.assertAlmostEqual(row['seconds'], report['timing']['median_seconds'][arm])
            self.assertAlmostEqual(row['fid'], report['fids'][arm])
            self.assertEqual(row['feature_sha256'], report['features'][arm])
            self.assertEqual(row['feature_path'], plot.rel(self.root / 'confirm/features' / (arm+'.npz')))
            params = json.loads(row['parameters_json'])
            backend, schedule = report['roles'][arm]
            self.assertEqual(params['reference_sha256'], report['features']['reference'])
            self.assertEqual(params['history_coefficients'], self.spec['schedules'][schedule])
            self.assertEqual(params['backend'], backend)
            np.testing.assert_allclose([row['fid_t95_lo'],row['fid_t95_hi']], report['fid_sensitivity'][arm]['t95'])
        self.assertEqual(len(self.pairs), 6)
        interaction, = [c for c in self.pairs if c['primary']]
        f = report['fids']
        delta = (f['native_selected']-f['native_stock'])-(f['bf16_selected']-f['bf16_stock'])
        self.assertLess(delta, 0.)
        self.assertAlmostEqual(interaction['difference'], delta)
        np.testing.assert_allclose(interaction['approximate_t95'], report['contrasts']['quantization_interaction']['t95'])
        lo, hi = interaction['approximate_t95']
        self.assertLess(lo,delta)
        self.assertGreater(hi,delta)
        notes = '\n'.join(reader.markdown(evidence))
        for f in report['fids'].values():
            self.assertIn(f'{f:.4f}', notes)
        from matplotlib import pyplot as plt
        with patch.object(plt,'close', wraps=plt.close) as close:
            plot.render(self.rows,self.pairs,self.base)
        figure = close.call_args.args[0]
        text = [item.get_text() for item in figure.texts]
        self.assertIn(reader.TITLE, text)
        self.assertTrue(all(row['label'] in text for row in self.rows))
        self.assertTrue(any(f'ΔFID {delta:+.4f}' in s and f'[{lo:+.4f}, {hi:+.4f}]' in s for s in text))
        self.assertEqual(len(figure.axes[0].containers), 4)
        self.assertEqual((self.base / 'fid_latency.pdf').read_bytes()[:5], b'%PDF-')
        self.assertEqual((self.base / 'fid_latency.png').read_bytes()[:8], b'\x89PNG\r\n\x1a\n')

    def test_nonstock_search_winner_uses_measured_native_difference(self):
        report = self.fixture(winner='mse')
        evidence = self.collect()
        self.assertEqual((evidence['global_winner'],evidence['confirmed_nonstock']), ('mse','mse'))
        self.assertEqual(evidence['native_winner_minus_stock'], report['contrasts']['native_selected_minus_stock'])
        winner, = [c for c in self.pairs if c['contrast']=='native_winner_minus_stock']
        self.assertEqual((winner['candidate'],winner['baseline']), ('native_selected','native_stock'))
        self.assertAlmostEqual(winner['difference'], evidence['native_winner_minus_stock']['value'])

    def test_resealed_reference_features_must_match_registered_reference_images(self):
        report = self.fixture()
        folder = self.root / 'confirm'
        path = folder / 'features/reference.npz'
        with np.load(path,allow_pickle=False) as bank:
            ids, features = bank['ids'], bank['features']
            provenance = json.loads(bank['provenance'].item())
        provenance['image_hashes'].reverse()
        np.savez_compressed(path, ids=ids, features=features, provenance=json.dumps(provenance))
        report['features']['reference'] = plot.digest(path)
        stage = plot.read(folder / 'completion.json')
        stage['ordinary']['feature_sha256']['reference'] = report['features']['reference']
        report['holdout'] = write_json(folder / 'completion.json', stage)
        end = plot.read(self.root / 'completion.json')
        end.update(holdout=report['holdout'], confirmation=write_json(self.root / 'confirmation.json', report))
        write_json(self.root / 'completion.json', end)
        seal(self.root)
        with self.assertRaisesRegex(ValueError, 'reference'):
            self.collect()
        self.assertEqual((self.rows,self.pairs), ([],[]))

    def test_wrong_heldout_timing_seed_rejected_with_resealed_clock(self):
        self.fixture(wrong_seed=True)
        with self.assertRaises(ValueError):
            self.collect()
        self.assertEqual((self.rows,self.pairs), ([],[]))

    def test_resealed_false_scores_and_interaction_interval_rejected(self):
        report = self.fixture()
        for name in ('fid','interaction','deletion'):
            with self.subTest(name=name):
                changed = json.loads(json.dumps(report))
                if name == 'fid':
                    changed['fids']['native_selected'] += 1.
                elif name == 'interaction':
                    changed['contrasts']['quantization_interaction']['t95'].reverse()
                else:
                    changed['deleted_scores'][2]['bf16_stock'] += 1.
                completion = plot.read(self.root / 'completion.json')
                completion['confirmation'] = write_json(self.root / 'confirmation.json', changed)
                write_json(self.root / 'completion.json', completion)
                seal(self.root)
                with self.assertRaises(ValueError):
                    self.collect()
                self.assertEqual((self.rows,self.pairs), ([],[]))


if __name__ == '__main__':
    unittest.main()
