"""Exercise verified SANA midpoint FID5000 publication with temporary populations and clocks."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import plot_fid_latency as plot
import plot_sana_midpoint_final as reader
import sana_midpoint_final5000 as source
from test_plot_sana_head_final import put, seal
from test_sana_midpoint_final5000 import gate_fixture


class MidpointFinalReport(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        results = self.base/'results'
        sana = results/'sana'
        self.out = sana/'midpoint_history_final5000_v1'
        self.parent = sana/'midpoint_history_image_fid_v1'
        self.donor = sana/'public_bias_final5000_v1'
        self.common = results/'common'
        self.source_plan = sana/'public_velocity_final5000_v1'
        for obj, key, path in [(plot,'ROOT',self.base), (plot,'RESULTS',results), (source,'ROOT',self.base),
                               (source,'OUT',self.out), (source.midpoint,'OUT',self.parent),
                               (source.final,'OUT',self.source_plan), (source.final.archived.public,'OUT',self.donor),
                               (source.final.archived.public,'COMMON',self.common)]:
            self.enterContext(patch.object(obj,key,path))
        self.rows = [dict(id=f'row-{i}', filename=f'file-{i}', category=str(i%10), seed=111+i)
                     for i in range(5000)]
        self.labels = source.midpoint.study.groups(self.rows)
        self.metrics = SimpleNamespace(values={})
        self.points, self.pairs, self.pending, self.rejected = [], [], [], []

    def collect(self):
        return reader.collect(plot,self.metrics,self.points,self.pairs,self.pending,self.rejected)

    def clock(self, folder, roles, run, medians):
        raw = dict(run=run, warmup=3, timed=10, order=source.final.timing_order(self.rows,roles),
                   median_seconds=medians, samples={
                       a:[dict(id=r['id'],seed=r['seed'],seconds=medians[a]) for r in self.rows[3:13]] for a in roles})
        return put(folder/'latency.json',raw)

    def decision(self, winner='fd', effect=-.25, ratio=1.01):
        search = {'stock':[1.,2.,3.], 'fd':[3.,1.,2.], 'mse':[3.,2.,1.]}[winner]
        spec, selection, confirmed = gate_fixture(search,search,effect,ratio)
        spec.update(native_projections=160,total_projections=200,settings=dict(steps=20,resolution=1024,guidance=4.5,batch_size=1),
                    scorer={'mode':'clean'},tf32={'cudnn':True,'matmul':False},wheel={'nunchaku':'wheel-hash'})
        self.spec = spec
        path = self.base/'manifest.json'
        manifest_sha = put(path,self.rows)
        ref_sha = source.objhash(['real-'+r['id'] for r in self.rows])
        final_manifest = dict(path=plot.rel(path),sha256=manifest_sha)
        common_sha = put(self.common/'protocol.json',{'files':{'final_manifest':final_manifest}})
        put(self.common/'reference_inputs.json',dict(n=5000,manifest=manifest_sha,
            ordered_ids_sha256=source.objhash([r['id'] for r in self.rows]),ordered_jpeg_sha256=ref_sha))
        donor_protocol = put(self.donor/'protocol.json',dict(scorer=spec['scorer']))
        donor_decision = put(self.donor/'decision.json',dict(arms=['stock'],physical={'stock':'release'},
                                                              protocol_sha256=donor_protocol))
        spec['confirm'] = dict(exclusions={plot.rel(path):manifest_sha})
        parent_protocol = put(self.parent/'protocol.json',spec)
        self.enterContext(patch.object(source,'PARENT',parent_protocol))
        self.plan = dict(panel=dict(n=5000,reference_jpeg_count=5000,manifest=plot.rel(path),manifest_sha256=manifest_sha,
                                   ordered_rows_sha256=source.objhash(self.rows),references_sha256=ref_sha),
                         reference_sha256=ref_sha, group_assignments_sha256=source.objhash(self.labels.tolist()),
                         common_protocol_sha256=common_sha, stock_protocol_sha256=donor_protocol,
                         stock_decision_sha256=donor_decision, physical={'released':spec['stock_transformer']},
                         settings=spec['settings'], gen_tf32=spec['tf32'], gpu='NVIDIA GeForce RTX 5090',
                         wheel=spec['wheel'], scorer=spec['scorer'])
        common_source = put(self.source_plan/'protocol.json', self.plan)
        self.enterContext(patch.object(source,'COMMON_SOURCE',common_source))
        self.plan.update(parent_protocol_sha256=parent_protocol,common_source_protocol_sha256=common_source,
                         schedules=spec['schedules'], timesteps=spec['timesteps'], sigmas=spec['sigmas'])
        self.protocol = put(self.out/'protocol.json',self.plan)
        self.enterContext(patch.object(reader,'PROTOCOL_SHA',self.protocol))
        sessions = {p:put(self.parent/p/'completion.json',dict(stage=p,independent_fid=selection['fids'][p]))
                    for p in source.midpoint.PASSES}
        selection.update(protocol=parent_protocol,prompts=400,fresh_images=2400,sessions=sessions)
        selection_sha = put(self.parent/'selection.json',selection)
        held = self.parent/'confirm'
        clock_sha = put(held/'latency.json',dict(median_seconds=confirmed['timing']['median_seconds']))
        confirmed['timing']['latency_sha256'] = clock_sha
        holdout_sha = put(held/'completion.json',dict(independent_fid=confirmed['fids'],timing=confirmed['timing']))
        confirmed.update(n=400,protocol=parent_protocol,selection=selection_sha,holdout=holdout_sha)
        confirm_sha = put(self.parent/'confirmation.json',confirmed)
        verified_parent = put(self.parent/'completion.json',dict(status='measured',n=400,new_search_images=2400,
                          new_confirmation_images=1600,holdout=holdout_sha,selection=selection_sha,
                          confirmation=confirm_sha,latency=clock_sha))
        seal(self.parent)
        self.choice = source.decision_values(spec,selection,confirmed)
        self.choice.update(protocol_sha256=self.protocol,parent=dict(verified_completion=verified_parent,selection=selection_sha,
                           confirmation=confirm_sha,latency=clock_sha,sessions=sessions))
        self.choice_sha = put(self.out/'decision.json', self.choice)

    def close(self):
        put(self.out/'completion.json',dict(status='closed',selected=self.choice['selected'],new_final_images=0,
                                            reused_stock_images=0,new_timed_calls=0,decision_sha256=self.choice_sha))
        seal(self.out)

    def measurements(self):
        a, count = self.choice['selected'], len(self.rows)
        self.real = np.linspace(-2.,2.,count,dtype=np.float32)[:,None]
        self.banks = {'stock':self.real+3., a:self.real+(.75+.125*self.labels[:,None]).astype(np.float32)}
        stats = source.estimates(self.banks,self.real,self.labels,dict(selected=a,baseline='stock'))
        self.stats = stats
        old_fields = dict(arms=['stock'],physical={'stock':'release'},protocol_sha256=self.plan['stock_protocol_sha256'],
                          gpu=self.plan['gpu'], references_sha256=self.plan['reference_sha256'], embeddings_sha256='text',
                          decision_sha256=self.plan['stock_decision_sha256'])
        self.old_run = put(self.donor/'execution.json',old_fields)
        old_seconds = {'stock':1.6}
        old_clock = self.clock(self.donor,['stock'],self.old_run,old_seconds)
        old_features = {'stock':'released-bank','reference':'archive-reference'}
        old_report = dict(n=count, arms=['stock'], run=self.old_run, physical=old_fields['physical'],
                          decision_sha256=old_fields['decision_sha256'], latency_sha256=old_clock,
                          order_sha256=source.objhash(source.midpoint.head.orders(self.rows,['stock'],'masked-kv/ordinary')),
                          feature_sha256=old_features, statistics={'scores':{'stock':stats['scores']['stock']}},
                          rows_sha256='archive-receipts', median_seconds=old_seconds)
        old_report_sha = put(self.donor/'confirmation.json',old_report)
        old_end = put(self.donor/'completion.json',dict(status='measured',n=count,unique_arms=1,run=self.old_run,
                      confirmation_sha256=old_report_sha,latency_sha256=old_clock))
        seal(self.donor)
        donor = dict(stock_completion_sha256=old_end,run=self.old_run,embeddings_sha256='text',feature_sha256=old_features,
                     score=stats['scores']['stock'],seconds=old_seconds['stock'],clock=plot.rel(self.donor/'latency.json'),
                     latency_sha256=old_clock)
        roles = ['stock',a]
        trace = {k:source.midpoint.solver.expected_trace(self.spec,('native',k)) for k in roles}
        physical = {k:source.objhash(v) for k,v in trace.items()}
        self.run = put(self.out/'execution.json',dict(protocol_sha256=self.protocol,decision_sha256=self.choice_sha,
                       embeddings_sha256='text',physical=physical,score_source=old_end,stock_run=self.old_run,
                       timed_arms=roles,generated_arms=[a]))
        times = {'stock':.80,a:.84}
        clock_sha = self.clock(self.out,roles,self.run,times)
        hashes = {'reference':'fresh-reference',a:'fresh-'+a}
        ordinary = dict(n=count,run=self.run,order_sha256=source.objhash(source.midpoint.head.orders(self.rows,[a],'masked-kv/ordinary')),
                        scores={a:stats['scores'][a]},ordered_receipts_sha256='fresh-receipts',feature_sha256=hashes)
        calls = dict(processes=[['boot',92,97]],sessions=1,n=count,trace={a:trace[a]},observations_sha256='c'*64)
        self.score = dict(n=count,stage='final5000',run=self.run,selected=a,physical=physical,new_quality_images=count,
                  reused_stock_images=count,schedule=self.choice['schedule'],calls=calls,ordinary=ordinary,stock_donor=donor,
                  statistics=stats,median_seconds=times,clock_sha256=clock_sha,timing_ratio=times[a]/times['stock'],
                  decision_sha256=self.choice_sha,groups_sha256=self.plan['group_assignments_sha256'])
        self.end = dict(status='measured',n=count,run=self.run,selected=a,new_final_images=count,reused_stock_images=count,
                        clock_sha256=clock_sha,decision_sha256=self.choice_sha,stock_completion_sha256=old_end)
        self.seal_measurements()
        self.reference_delta = 0.
        self.bank_reads = []

        def bank(_plot,folder,rows,features,key,scorer,run,receipts):
            self.bank_reads.append((folder,key))
            self.assertEqual(rows,self.rows)
            self.assertEqual(scorer,self.plan['scorer'])
            if folder == self.donor:
                self.assertEqual((features,run,receipts),(old_features,self.old_run,'archive-receipts'))
            else:
                self.assertEqual((folder,features,run,receipts),(self.out,hashes,self.run,'fresh-receipts'))
            values = self.banks[key] if key != 'reference' else self.real+(self.reference_delta if folder==self.out else 0.)
            image_hashes = [('real-' if key=='reference' else key+'-')+r['id'] for r in rows]
            return values, {'image_hashes':image_hashes}, folder/'ordinary/features'/(key+'.npz')

        # The generator varies in one coordinate; exact FID on this subspace includes every nonzero moment.
        self.enterContext(patch.object(reader,'read_bank',side_effect=bank))

    def seal_measurements(self):
        self.end['confirmation_sha256'] = put(self.out/'confirmation.json',self.score)
        put(self.out/'completion.json',self.end)
        seal(self.out)

    def test_registered_without_verified_completion_publishes_no_points(self):
        self.assertIsNone(self.collect())
        self.assertFalse(self.pending)
        put(self.out/'protocol.json',{'stage':'registered'})
        put(self.out/'confirmation.json',{'partial':True})
        with patch.object(plot,'read',side_effect=AssertionError('opened unsealed study')):
            self.assertIsNone(self.collect())
        self.assertTrue(self.pending)
        self.assertEqual((self.points,self.pairs,self.rejected),([],[],[]))

    def test_closed_zero_records_reason_without_a_donor_seal(self):
        self.decision(winner='stock')
        self.close()
        result = self.collect()
        self.assertEqual((result['status'],result['selected'],result['n']),('closed','stock',0))
        self.assertEqual(len(self.rejected),1)
        self.assertEqual(self.rejected[0]['n'],0)
        self.assertIn('stock',self.rejected[0]['reason'])
        self.assertEqual((self.points,self.pairs,self.pending),([],[],[]))
        self.assertIn(self.rejected[0]['reason'],'\n'.join(reader.markdown(result)))

    def test_closed_nonstock_records_both_failed_gates(self):
        self.decision(winner='mse',effect=0.,ratio=1.051)
        self.close()
        result = self.collect()
        self.assertEqual((result['selected'],result['new_final_images'],result['reused_stock_images'],result['new_timed_calls']),
                         ('mse',0,0,0))
        self.assertIn('FID',result['reason'])
        self.assertIn('latency',result['reason'])
        self.assertEqual((self.points,self.pairs,self.pending),([],[],[]))

    def test_resealed_forged_promotion_after_missing_latency_gate(self):
        self.decision(winner='mse',ratio=1.05001)
        self.assertFalse(self.choice['promote'])
        self.choice.update(promote=True,new_final_images=5000,new_timed_calls=20)
        self.choice_sha = put(self.out/'decision.json',self.choice)
        self.close()
        with self.assertRaises(ValueError):
            self.collect()
        self.assertEqual((self.points,self.pairs,self.rejected),([],[],[]))

    def test_promoted_candidate_and_archived_stock_have_one_new_clock(self):
        self.decision(winner='mse')
        self.measurements()
        result = self.collect()
        self.assertEqual((result['status'],result['selected']),('measured','mse'))
        self.assertEqual([(r['method'],r['seconds']) for r in self.points],[('stock',.80),('mse',.84)])
        self.assertEqual({r['protocol'] for r in self.points},{reader.PANEL})
        self.assertEqual({r['timing_source'] for r in self.points},{plot.rel(self.out/'latency.json')})
        self.assertEqual({r['timing_sha256'] for r in self.points},{self.end['clock_sha256']})
        self.assertEqual({(r['count'],r['calls']) for r in self.points},{(5000,10)})
        self.assertEqual([r['feature_sha256'] for r in self.points],['released-bank','fresh-mse'])
        self.assertEqual(self.points[0]['feature_path'],plot.rel(self.donor/'ordinary/features/stock.npz'))
        params = [json.loads(r['parameters_json']) for r in self.points]
        self.assertEqual([p['generation_run'] for p in params],[self.old_run,self.run])
        self.assertEqual([p['timing_run'] for p in params],[self.run,self.run])
        self.assertEqual(params[0]['physical'],'release')
        self.assertEqual(params[1]['physical'],self.choice['physical'])
        pair, = self.pairs
        self.assertEqual(pair,result['paired'])
        self.assertEqual((pair['candidate'],pair['baseline'],pair['groups']),('mse','stock',10))
        expected = self.stats['contrasts']['selected_minus_baseline']
        np.testing.assert_allclose([pair['difference'],*pair['approximate_t95']],[expected['delta'],*expected['approximate_t95']])
        self.assertLess(pair['approximate_t95'][0],pair['approximate_t95'][1])
        for row in self.points:
            a = row['method']
            self.assertAlmostEqual(row['fid'],self.stats['scores'][a]['fid'])
            self.assertLessEqual(row['fid_t95_lo'],row['fid'])
            self.assertGreaterEqual(row['fid_t95_hi'],row['fid'])
        self.assertCountEqual(self.bank_reads,[(self.out,'mse'),(self.out,'reference'),(self.donor,'stock'),(self.donor,'reference')])
        self.assertEqual((self.pending,self.rejected),([],[]))
        self.assertTrue(reader.markdown(result))
        json.dumps(result,allow_nan=False)

    def test_resealed_numeric_tampering_and_donor_feature_mismatch(self):
        self.decision()
        self.measurements()
        original = json.dumps(self.score)
        for field in ('deletion','stock_identity','trajectory','feature_array'):
            with self.subTest(field=field):
                self.score = json.loads(original)
                self.reference_delta = .01 if field=='feature_array' else 0.
                if field=='deletion':
                    self.score['statistics']['deleted_scores'][3]['fd']['fid'] += 1.
                elif field=='stock_identity':
                    self.score['stock_donor']['feature_sha256']['stock'] = 'other-bank'
                elif field=='trajectory':
                    self.score['calls']['trace']['fd']['history_coefficients'][2] = .8125
                self.seal_measurements()
                with self.assertRaises(ValueError):
                    self.collect()
                self.assertEqual((self.points,self.pairs),([],[]))

    def test_resealed_clock_with_wrong_seed_fails(self):
        self.decision()
        self.measurements()
        clock = self.out/'latency.json'
        raw = plot.read(clock)
        raw['samples']['stock'][0]['seed'] += 10
        self.end['clock_sha256'] = self.score['clock_sha256'] = put(clock,raw)
        self.seal_measurements()
        with self.assertRaises(ValueError):
            self.collect()
        self.assertEqual((self.points,self.pairs),([],[]))

    def test_promoted_comparison_waits_for_verified_donor(self):
        self.decision()
        self.measurements()
        (self.donor/'verified.sha256').unlink()
        self.assertIsNone(self.collect())
        self.assertIn(plot.rel(self.donor/'verified.sha256'),self.pending[0]['missing'])
        self.assertEqual((self.points,self.pairs,self.rejected,self.bank_reads),([],[],[],[]))


if __name__ == '__main__':
    unittest.main()
