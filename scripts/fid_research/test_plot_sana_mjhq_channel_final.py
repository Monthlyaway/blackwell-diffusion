import csv
from io import StringIO
import json
from unittest import TestCase
from unittest.mock import patch

import plot_fid_latency as plot
import plot_deployment_summary as deployment
import plot_sana_head_common as common
import plot_sana_mjhq_channel_final as reader
import test_plot_sana_blend_final as bridge
from test_plot_sana_head_final import put, seal
from test_sana_mjhq_channel_final5000 import fixture

src=reader.source


def observed_trace(spec, gains):
    trace = src.holdout.deploy.expected_trace(spec, ('native', gains))
    trace['denoiser_timesteps'] = [[float(t) for t in pair] for pair in trace['denoiser_timesteps']]
    return trace


class Registration(TestCase):
    def test_reader_matches_frozen_final_protocol(self):
        self.assertEqual(reader.PROTOCOL_SHA, plot.digest(src.OUT/'protocol.json'))


class ChannelPublication(TestCase):
    def setUp(self):
        # Reuse the four-family common-cohort fixture and its independently measured release.
        h=self.base=bridge.BlendPublication()
        h.setUp()
        self.addCleanup(h.doCleanups)
        self.f=h.f
        self.rows=h.rows
        self.root=h.root.parent/src.OUT.name
        self.parent=h.root.parent/src.TRAIN.name
        self.donor=h.donor
        self.root.mkdir()
        self.parent.mkdir()
        self.plan=dict(h.plan,gate=put(self.root/'gate.json',{'fit_n':120}))
        proto=plot.read(src.TRAIN/'holdout_protocol.json')
        proto.update(stock_transformer=h.hold['stock_transformer'],scorer=h.hold['scorer'])
        self.spec=proto
        self.plan.update(holdout_protocol=put(self.parent/'holdout_protocol.json',proto),
                         holdout_implementation=put(self.parent/'holdout_implementation.json',{'implementation':1}),
                         timing_order=reader.objhash(reader.timing_order(self.rows,['stock','selected'])))
        self.proof=put(self.root/'protocol.json',self.plan)
        self.enterContext(patch.object(reader,'PROTOCOL_SHA',self.proof))
        self.enterContext(patch.multiple(src,GATE=self.plan['gate'],IMPL=self.plan['holdout_implementation']))
        self.points,self.pairs,self.pending,self.rejected=[],[],[],[]

    def gate(self,*,stock=False):
        choice,result=fixture(stock=stock)
        self.choice=choice
        self.enterContext(patch.object(src.holdout,'chosen',return_value=choice))
        origin=dict(optimizer_sha256=self.spec['optimizer_sha256'],selection_sha256=put(self.parent/'selection.json',choice),
                    protocol_sha256=self.plan['holdout_protocol'],implementation_sha256=self.plan['holdout_implementation'])
        result.update(origin)
        if not stock:
            result['latency_sha256']=put(self.parent/'confirm/latency.json',dict(median_seconds=result['median_seconds']))
            result['observed_calls']=dict(processes=[['boot',1,2]], traces={
                'native_stock':observed_trace(self.spec,[0.]*32),'native_selected':observed_trace(self.spec,choice['gains'])})
        result_hash=put(self.parent/'holdout_result.json',result)
        (self.parent/'holdout_report.md').write_text('holdout')
        hold=self.parent/'holdout_completion.json'
        completion=put(hold,dict(**origin,status=result['status'],promoted=result['promoted'],
                       new_quality_images=result['new_quality_images'],result_sha256=result_hash,
                       report_sha256=plot.digest(self.parent/'holdout_report.md')))
        (self.parent/'holdout.verified.sha256').write_text(f'{completion}  {plot.rel(hold)}\n')
        route=src.eligibility(choice,result)
        route.update(selected=choice['selected'],gains=choice['gains'],fit_fid=result['fit_fid'],holdout_completion=completion,
                     holdout_result=result_hash,protocol=self.proof)
        self.decision=put(self.root/'decision.json',route)
        return route

    def publish(self):
        seal(self.root)
        (self.root/'README.md').write_text('report')
        csv_path=self.root/'deployment_sources.csv'
        put(self.root/'publication.json',dict(report=plot.digest(self.root/'README.md'),
            completion=plot.digest(self.root/'completion.json'),deployment_sources=plot.digest(csv_path) if csv_path.exists() else None))

    def collect(self):
        return reader.collect(plot,self.f.fid,self.points,self.pairs,self.pending,self.rejected)

    def test_absent_or_unverified_has_no_points(self):
        with patch.object(plot,'read',side_effect=AssertionError('opened partial data')):
            self.assertIsNone(self.collect())
            (self.root/'protocol.json').unlink()
            self.assertIsNone(self.collect())
        self.assertEqual((self.points,self.pairs),([],[]))

    def test_sealed_closed_route_and_wrong_seal(self):
        self.gate(stock=True)
        put(self.root/'completion.json',dict(status='closed',n=0,new_final_images=0,reused_stock_images=0,warmups=0,
                                           new_timed_calls=0,reason='stock_selected',decision=self.decision))
        self.publish()
        self.assertEqual(self.collect()['status'],'closed')
        self.assertEqual((self.points,self.pairs),([],[]))
        (self.root/'verified.sha256').write_text('bad')
        with self.assertRaisesRegex(ValueError,'Verification marker'):
            self.collect()

    def measured(self):
        h=self.base
        h.decision()
        h.measured()
        (h.root/'verified.sha256').unlink()
        route=self.gate()
        tr=observed_trace(self.spec,route['gains'])
        donor=h.report['stock_donor']
        run=put(self.root/'execution.json',dict(protocol=self.proof,decision=self.decision,embeddings=donor['embeddings_sha256'],
                stock_completion=donor['stock_completion_sha256'],selected=route['selected'],gains=route['gains'],trace=reader.objhash({'selected':tr})))
        raw=self.f.raw
        native=self.f.arrays[self.donor/'ordinary/features/stock.npz']
        selected=raw+.6
        hashes={k:plot.digest(self.f.features(plot.rel(self.root/'ordinary/features'/(k+'.npz')),a))
                for k,a in [('reference',raw),('selected',selected)]}
        stats=src.estimates({'stock':native,'selected':selected},raw,h.labels,dict(selected='selected',baseline='stock'))
        rec=dict(n=5000,run=run,decision=self.decision,gains=route['gains'],donor=donor,statistics=stats,
                 observations=dict(n=5000,processes=[['boot',31,5]],traces={'selected':tr}),
                 ordinary=dict(run=run,n=5000,feature_sha256=hashes,ordered_receipts_sha256='receipts',
                     order_sha256=reader.objhash(src.head.orders(self.rows,['selected'],'masked-kv/ordinary')),scores={'selected':stats['scores']['selected']}))
        self.quality=put(self.root/'quality.json',rec)
        tx=put(self.root/'timing_execution.json',dict(quality=self.quality,decision=self.decision,protocol=self.proof,
               arms=['stock','selected'],order=self.plan['timing_order']))
        self.session=put(self.root/'timing_session.json',dict(execution=tx,process=['boot',46,9]))
        seconds=dict(stock=.85,selected=.84)
        clock=h.clock(self.root,self.session,seconds)
        confirmation=put(self.root/'confirmation.json',dict(quality=self.quality,decision=self.decision,n=5000,clock=clock,
                     median_seconds=seconds,timing_ratio=.84/.85))
        put(self.root/'completion.json',dict(status='measured',n=5000,new_final_images=5000,reused_stock_images=5000,warmups=6,
                new_timed_calls=20,decision=self.decision,confirmation_sha256=confirmation,quality_sha256=self.quality,latency_sha256=clock))
        original=dict(model='sana',protocol='sana_public5000',method='stock',count=5000,steps=20,resolution=1024,
                      manifest=plot.rel(self.f.manifest),manifest_sha256=plot.digest(self.f.manifest),
                      generated=plot.rel(self.donor/'ordinary/features/stock.npz'),generated_sha256=donor['feature_sha256']['stock'],
                      reference=plot.rel(self.donor/'ordinary/features/reference.npz'),reference_sha256=donor['feature_sha256']['reference'],
                      timing_source=plot.rel(self.donor/'latency.json'),timing_sha256=donor['latency_sha256'],samples_key='samples/stock',
                      score_source=plot.rel(self.donor/'confirmation.json'),score_sha256=plot.digest(self.donor/'confirmation.json'),
                      fid_key='statistics/scores/stock/fid',fid=donor['score']['fid'],seconds=1.5,min_seconds=1.5,max_seconds=1.5,calls=10)
        with (self.donor/'deployment_sources.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(original));writer.writeheader();writer.writerow(original)
        with patch.multiple(src,OUT=self.root,DONOR=self.donor,ROOT=plot.ROOT),patch.object(src,'release_source',return_value=original),\
                patch.object(src,'verify_point'):
            body,_=src.deployment_table(rec,seconds)
        (self.root/'deployment_sources.csv').write_text(body)
        self.publish()
        def bank(_,folder,rows,proofs,key,policy,generation,receipts):
            path=folder/'ordinary/features'/(key+'.npz')
            self.assertEqual(plot.digest(path),proofs[key])
            self.assertEqual(generation,donor['run'] if folder==self.donor else run)
            return self.f.arrays[path],{'image_hashes':[self.f.image_sha]*len(rows)},path
        self.enterContext(patch.object(reader,'read_bank',side_effect=bank))

    def test_verified_pair_on_common_figure_with_fresh_session(self):
        self.measured()
        self.collect()
        stock,candidate=self.points
        release=self.base.release
        self.assertEqual(stock['feature_path'],release['feature_path'])
        self.assertEqual(stock['score_sha256'],candidate['score_sha256'])
        self.assertEqual(self.quality,candidate['score_sha256'])
        self.assertNotEqual(stock['timing_source'],release['timing_source'])
        self.assertEqual(stock['timing_source'],candidate['timing_source'])
        self.assertEqual(json.loads(stock['parameters_json'])['timing_run'],self.session)
        self.assertEqual(json.loads(stock['parameters_json'])['generation_run'],json.loads(release['parameters_json'])['run'])
        f=self.f
        interim=deployment.panel_rows([release,*self.points],'sana')
        self.assertEqual([r['method'] for r in interim],['stock',reader.PANEL+'/stock',reader.PANEL+'/selected'])
        self.assertEqual([r['common_timing_session'] for r in interim],['T1','T2','T2'])
        close=plot.plt.close
        with patch.object(plot.plt,'close',wraps=close) as closed:
            plot.render(self.points,self.pairs,f.output)
        figure=closed.call_args.args[0]
        text=[artist.get_text() for artist in figure.texts]
        self.assertIn(reader.TITLE,text)
        self.assertTrue(any('FID120 channel update − released stock' in label for label in text))
        base=self.base.fixture
        self.assertTrue(f.publish(base.other+[release,*self.points],base.markers,paired=self.pairs))
        target=f.output/'common_final5000'
        with (target/'fid_latency_main.csv').open() as stream:
            rows=list(csv.DictReader(stream))
        paired=[r for r in rows if r['source_protocol']==reader.PANEL]
        self.assertEqual(len(paired),2)
        external=next(r for r in rows if r['source_protocol']==common.PUBLIC)
        self.assertEqual(paired[0]['common_timing_session'],paired[1]['common_timing_session'])
        self.assertNotEqual(paired[0]['common_timing_session'],external['common_timing_session'])
        self.assertTrue(any(r['channel_minus_stock_fid'] for r in paired))
        old_delta=self.pairs[0]['difference']
        others=[r for r in base.other if r['model']!='pixart']
        f.pixart(others,reference=f.raw+.4)
        self.assertTrue(f.publish(others+[release,*self.points],base.markers,paired=self.pairs))
        revised=plot.read(target/'sources.json')[reader.PANEL]['paired']
        self.assertEqual(revised['reference'],'common_array_recomputed')
        with (target/'fid_latency_main.csv').open() as stream:
            points={r['method'].split('/')[-1]:r for r in csv.DictReader(stream) if r['source_protocol']==reader.PANEL}
        self.assertAlmostEqual(revised['difference'],float(points['selected']['fid'])-float(points['stock']['fid']))
        self.assertNotAlmostEqual(old_delta,revised['difference'])
        self.assertNotAlmostEqual(float(points['selected']['fid_t95_lo']),candidate['fid_t95_lo'])

    def test_resealed_substitution_in_csv_or_sampling_session_rejected(self):
        self.measured()
        path=self.root/'deployment_sources.csv'
        original=path.read_text()
        rows=list(csv.DictReader(StringIO(original)))
        rows[1]['timing_source']=rows[0]['timing_source']
        with path.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        self.publish()
        with self.assertRaisesRegex(ValueError,'publication source'):
            self.collect()
        path.write_text(original)
        self.publish()
        session=plot.read(self.root/'timing_session.json')
        put(self.root/'timing_session.json',dict(session,process=['boot',31,5]))
        with self.assertRaisesRegex(ValueError,'timing session'):
            self.collect()
        self.assertEqual((self.points,self.pairs),([],[]))
