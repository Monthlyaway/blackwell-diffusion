"""CPU publication checks for synthetic terminal-velocity FID5000 pairs on the common panel."""
import csv
import json
import unittest
from unittest.mock import patch

import numpy as np

import plot_fid_latency as plot
import plot_common_native_final as native
import plot_deployment_summary as deployment
import plot_sana_blend_final as reader
import plot_sana_head_common as common
from test_plot_sana_head_final import put, seal
import test_plot_sana_head_common as fixtures
from test_sana_blend_final5000 import evidence


src = reader.source


class BlendPublication(unittest.TestCase):
    def setUp(self):
        plan, hold, search, gate = (plot.read(path) for path in (src.OUT/'protocol.json',src.holdout.OUT/'holdout_protocol.json',
                                            src.holdout.OUT/'protocol.json',src.OUT/'gate.json'))
        h = self.fixture = fixtures.PromotedHeadDisplay()
        h.setUp()
        self.addCleanup(h.doCleanups)
        f = self.f = h.f
        self.root = h.target.parent/src.OUT.name
        self.parent = self.root.parent/src.holdout.OUT.name
        self.rows, self.labels = h.cohort,h.labels
        self.donor = h.donor
        (h.target/'verified.sha256').unlink()
        self.enterContext(patch.multiple(src.holdout,ROOT=f.root,OUT=self.parent))
        self.enterContext(patch.object(src.reference.archived.public,'COMMON',f.protocol.parent))
        self.hold = hold
        # Exact release registration for the solver, two native searches, and their disjoint holdout.
        self.hold_sha = put(self.parent/'holdout_protocol.json',hold)
        put(self.parent/'protocol.json',search)
        put(self.root/'gate.json',gate)
        self.enterContext(patch.object(src,'GATE',plot.digest(self.root/'gate.json')))
        self.enterContext(patch.object(reader.development,'PLAN',self.hold_sha))
        identity = dict(arms=['stock'],physical={'stock':hold['stock_transformer']})
        ds = put(self.donor/'protocol.json',dict(scorer=hold['scorer']))
        dc = put(self.donor/'decision.json',identity)
        refsha = src.objhash([f.image_sha]*len(self.rows))
        manifest = plot.digest(f.manifest)
        put(f.protocol.parent/'reference_inputs.json',dict(n=5000,manifest=manifest,ordered_ids_sha256=src.objhash(f.ids),
                                                           ordered_jpeg_sha256=refsha))
        self.plan = dict(plan,gate_sha256=src.GATE,holdout_protocol=self.hold_sha,search_protocol=plot.digest(self.parent/'protocol.json'),
                         stock_protocol_sha256=ds,stock_decision_sha256=dc,common_protocol_sha256=plot.digest(f.protocol),
                         reference_sha256=refsha,group_assignments_sha256=src.objhash(self.labels.tolist()),
                         panel=dict(n=5000,reference_jpeg_count=5000,manifest=plot.rel(f.manifest),manifest_sha256=manifest,
                                    ordered_rows_sha256=src.objhash(self.rows),references_sha256=refsha))
        self.proof = put(self.root/'protocol.json',self.plan)
        self.enterContext(patch.object(reader,'PROTOCOL_SHA',self.proof))
        self.points,self.pairs,self.pending,self.rejected = [],[],[],[]

    def decision(self, **params):
        selection, conf = evidence(**params)
        sessions, processes = {}, {}
        for idx, stage in enumerate(src.search.PASSES):
            process = ['boot',10+idx,9]
            sessions[stage] = put(self.parent/stage/'completion.json',dict(process=process,independent_fid=selection['fids'][stage]))
            processes[stage] = process
        selection.update(sessions=sessions,processes=processes,protocol_sha256=self.plan['search_protocol'],
                         implementation=put(self.parent/'implementation.json',dict(version=1)))
        select = self.parent/'selection.json'
        selection_sha = put(select,selection)
        (self.parent/'selection.verified.sha256').write_text(f'{selection_sha}  {plot.rel(select)}\n')
        clock = put(self.parent/'confirm/latency.json',dict(median_seconds=conf['median_seconds']))
        conf.update(n=400,latency_sha256=clock,protocol=self.hold_sha,selection=selection_sha,calls=dict(processes=[['boot',40,51]]))
        confirmed = put(self.parent/'confirmation.json',conf)
        completion = put(self.parent/'completion.json',dict(status='measured',n=400,new_confirmation_images=1600,
                                                            latency=clock,confirmation=confirmed,selection=selection_sha))
        seal(self.parent)
        self.choice = src.eligibility(selection,conf)
        self.choice.update(protocol_sha256=self.proof,verified_completion=completion,selection=selection_sha,confirmation=confirmed,latency=clock)
        self.decision_sha = put(self.root/'decision.json',self.choice)

    def clock(self, folder, run, seconds):
        arms = list(seconds)
        return put(folder/'latency.json',dict(run=run,warmup=3,timed=10,median_seconds=seconds,
            samples={a:[dict(id=r['id'],seed=r['seed'],seconds=s) for r in self.rows[3:13]] for a,s in seconds.items()},
            order=reader.timing_order(self.rows,arms)))

    def measured(self):
        f = self.f
        arm = self.choice['selected']
        alpha = self.choice['alpha']
        stock, candidate = f.raw+2., f.raw+(.4+self.labels*.05).astype(np.float32)[:,None]
        stats = src.estimates({'stock':stock,arm:candidate},f.raw,self.labels,dict(selected=arm,baseline='stock'))
        self.bank_proofs = {}
        def files(folder,role,array):
            keys = {a:plot.digest(f.features(plot.rel(folder/'ordinary/features'/(a+'.npz')),x))
                    for a,x in [('reference',f.raw),(role,array)]}
            self.bank_proofs[folder] = keys
            return keys
        features = files(self.donor,'stock',stock)
        release = self.plan['physical']['released']
        metadata = dict(arms=['stock'],physical={'stock':release},decision_sha256=self.plan['stock_decision_sha256'])
        old = put(self.donor/'execution.json',dict(metadata,protocol_sha256=self.plan['stock_protocol_sha256'],gpu=self.plan['gpu'],
                  references_sha256=self.plan['reference_sha256'],embeddings_sha256='embedding'))
        old_clock = self.clock(self.donor,old,{'stock':1.5})
        def order(roles):
            return src.objhash(src.holdout.head.orders(self.rows,roles,'masked-kv/ordinary'))
        old_score = put(self.donor/'confirmation.json',dict(metadata,n=5000,run=old,order_sha256=order(['stock']),feature_sha256=features,
                  rows_sha256='oldrows',latency_sha256=old_clock,median_seconds={'stock':1.5},statistics=dict(scores={'stock':stats['scores']['stock']})))
        donor_sha = put(self.donor/'completion.json',dict(status='measured',n=5000,run=old,unique_arms=1,confirmation_sha256=old_score,
                                                         latency_sha256=old_clock))
        seal(self.donor)
        roles = {'stock':['native',0.],arm:['native',alpha]}
        traces = {k:src.holdout.deploy.expected_trace(self.hold,v) for k,v in roles.items()}
        self.run = put(self.root/'execution.json',dict(protocol=self.proof,decision=self.decision_sha,donor=donor_sha,embeddings='embedding',
                            timed_roles=roles,generated=[arm],traces={k:src.objhash(v) for k,v in traces.items()}))
        seconds = {'stock':.78,arm:.79}
        self.latency = self.clock(self.root,self.run,seconds)
        ordinary = dict(n=5000,run=self.run,order_sha256=order([arm]),feature_sha256=files(self.root,arm,candidate),
                        ordered_receipts_sha256='newrows',scores={arm:stats['scores'][arm]})
        donor = dict(stock_completion_sha256=donor_sha,run=old,embeddings_sha256='embedding',feature_sha256=features,score=stats['scores']['stock'],
                     clock=plot.rel(self.donor/'latency.json'),latency_sha256=old_clock,seconds=1.5)
        self.report = dict(n=5000,run=self.run,selected=arm,alpha=alpha,decision=self.decision_sha,stock_donor=donor,ordinary=ordinary,
                           calls=dict(n=5000,processes=[['boot',323,4]],traces={arm:traces[arm]}),statistics=stats,
                           median_seconds=seconds,timing_ratio=.79/.78,latency_sha256=self.latency)
        self.reseal()
        self.reference_shift = 0.
        def bank(_,folder,rows,hashes,key,policy,run,receipts):
            self.assertEqual(rows,self.rows)
            self.assertEqual(hashes,self.bank_proofs[folder])
            self.assertEqual(policy,self.hold['scorer'])
            self.assertEqual((run,receipts),(old,'oldrows') if folder==self.donor else (self.run,'newrows'))
            path = folder/'ordinary/features'/(key+'.npz')
            array = f.arrays[path]
            if folder==self.root and key=='reference':
                array = array+self.reference_shift
            return array,{'image_hashes':[f.image_sha]*len(rows)},path
        self.enterContext(patch.object(reader,'read_bank',side_effect=bank))
        params = dict(reference_array_sha256=native.matrix_sha(f.raw),physical=release,run=old)
        item = plot.Arm(self.donor/'ordinary/features/stock.npz',features['stock'],stats['scores']['stock']['fid'],
                        dict(seconds=[1.5]*10,median_seconds=1.5),params,['stock'],'stock','Release','official')
        self.release = plot.development_row('sana',common.PUBLIC,item,5000,f.ids,plot.digest(f.manifest),20,
                             self.donor/'confirmation.json',self.donor/'latency.json',self.donor/'decision.json')

    def reseal(self):
        score = put(self.root/'confirmation.json',self.report)
        put(self.root/'completion.json',dict(status='measured',n=5000,new_final_images=5000,reused_stock_images=5000,new_timed_calls=20,
                                             decision=self.decision_sha,confirmation=score,latency=self.latency))
        seal(self.root)

    def collect(self):
        return reader.collect(plot,self.f.fid,self.points,self.pairs,self.pending,self.rejected)

    def test_unsealed_registration_never_reads_partial_scores(self):
        with patch.object(plot,'read',side_effect=AssertionError('partial final was opened')):
            self.assertIsNone(self.collect())
        self.assertTrue(self.pending)
        self.assertEqual((self.points,self.pairs,self.rejected),([],[],[]))

    def test_gate_zero_or_failed_holdout_has_no_endpoint(self):
        for params,reason in [(dict(stock_wins=True),'stock won'),(dict(quality=.1,latency=1.06),'latency ratio')]:
            self.decision(**params)
            end = dict(status='closed',n=0,new_final_images=0,reused_stock_images=0,new_timed_calls=0,decision=self.decision_sha)
            put(self.root/'completion.json',end)
            seal(self.root)
            closed = self.collect()
            self.assertIn(reason,'\n'.join(reader.markdown(closed)))
            self.assertEqual((self.points,self.pairs,closed['n']),([],[],0))
            self.assertEqual(common.published_rows(plot,[],common.BLEND),closed)
            put(self.root/'completion.json',dict(end,new_timed_calls=20))
            seal(self.root)
            with self.assertRaisesRegex(ValueError,'nonzero'):
                self.collect()

    def test_measured_unifies_reference_and_preserves_external_stock_clock_provenance(self):
        self.decision()
        self.measured()
        report = self.collect()
        self.assertIn('5,000 fresh images','\n'.join(reader.markdown(report)))
        self.assertEqual([p['seconds'] for p in self.points],[.78,.79])
        stock,candidate = self.points
        self.assertEqual(stock['feature_path'],self.release['feature_path'])
        self.assertNotEqual(stock['timing_source'],self.release['timing_source'])
        self.assertEqual(candidate['timing_source'],stock['timing_source'])
        with self.assertRaisesRegex(ValueError,'clock'):
            common.published_rows(plot,[self.release,stock,dict(candidate,timing_sha256='another')],reader.PANEL,self.pairs,self.f.fid)
        with self.assertRaisesRegex(ValueError,'paired interval'):
            common.published_rows(plot,[self.release,*self.points],reader.PANEL,[],self.f.fid)
        self.assertEqual(json.loads(stock['parameters_json'])['generation_run'],json.loads(self.release['parameters_json'])['run'])
        self.assertEqual(json.loads(candidate['parameters_json'])['generation_run'],self.run)
        f = self.f
        native_rows = [self.release,*self.points]
        deployment.draw(native_rows,f.output,plot.STYLE,paired=self.pairs)
        plot.render(self.points,self.pairs,f.output)
        for shift in (0.,.4):
            others = [r for r in self.fixture.other if r['model']!='pixart']
            f.pixart(others,reference=f.raw+shift)
            self.assertTrue(f.publish(others+native_rows,self.fixture.markers,paired=self.pairs))
            folder = f.output/'common_final5000'
            with (folder/'fid_latency_main.csv').open() as stream:
                displayed = {r['method'].split('/')[-1]:r for r in csv.DictReader(stream) if r['source_protocol']==reader.PANEL}
            pair = plot.read(folder/'sources.json')[reader.PANEL]['paired']
            self.assertEqual(pair['reference'],'common_array_recomputed' if shift else 'same_array')
            a,b = displayed[candidate['method']],displayed['stock']
            self.assertEqual(a['common_timing_session'],b['common_timing_session'])
            self.assertAlmostEqual(float(a['blend_minus_stock_fid']),float(a['fid'])-float(b['fid']))
            if shift:
                self.assertNotAlmostEqual(float(a['blend_minus_stock_fid']),self.pairs[0]['difference'])
                self.assertNotAlmostEqual(float(a['fid_t95_lo']),candidate['fid_t95_lo'])
            self.assertGreater((folder/'fid_latency_main.pdf').stat().st_size,100)
            self.assertGreater((folder/'fid_latency_main.png').stat().st_size,100)

    def test_corrupt_reference_clock_or_trajectory_rejected(self):
        self.decision()
        self.measured()
        self.reference_shift = .025
        with self.assertRaisesRegex(ValueError,'reference features'):
            self.collect()
        self.reference_shift = 0.
        previous = self.report['latency_sha256']
        self.report['latency_sha256'] = self.report['stock_donor']['latency_sha256']
        self.reseal()
        with self.assertRaisesRegex(ValueError,'clock'):
            self.collect()
        self.report['latency_sha256'] = previous
        self.report['calls']['traces'][self.choice['selected']]['alpha'] = 0.
        self.reseal()
        with self.assertRaisesRegex(ValueError,'solver trace'):
            self.collect()
        self.assertEqual((self.points,self.pairs),([],[]))


if __name__=='__main__':
    unittest.main()
