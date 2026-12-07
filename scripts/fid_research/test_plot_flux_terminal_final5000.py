"""Test final FLUX chart routing, final timing, paired estimates and study priority on temporary receipts."""
import csv
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

import plot_flux_terminal_final5000 as reader
import plot_common_native_final as common
import plot_fid_latency as plot
from plot_deployment_summary import draw, panel_rows
from search_fid_features import fid_terms
from search_flux_gains import save
import test_plot_common_native_final as common_fixtures

final = reader.final


def sha(name):
    return hashlib.sha256(name.encode()).hexdigest()


class FrozenArchive(TestCase):
    def test_real_reader_verification_is_read_only_and_hashes_the_actual_arrays(self):
        with TemporaryDirectory() as temp, ExitStack() as stack:
            root=Path(temp)
            implementation=root/'implementation.json'
            save(implementation,{'binding':'fixture'})
            before=implementation.stat().st_mtime_ns
            stack.enter_context(patch.object(final,'OUT',root))
            register=stack.enter_context(patch.object(final,'register',return_value=([],[],{})))
            estimate=stack.enter_context(patch.object(final,'estimates',side_effect=lambda *args:{'fixture':True}))
            banks={a:np.zeros((10,2048),dtype=np.float32) for a in final.ARMS}
            real=np.ones((10,2048),dtype=np.float32)
            labels=np.arange(10)
            def replay(stage):
                self.assertEqual(stage,'verify')
                final.register()
                for module in (final, final.fit, final.panel, final.confirm):
                    module.save(implementation,{'binding':'fixture'},immutable=True)
                    with self.assertRaises(ValueError):
                        module.save(implementation,{'binding':'changed'},immutable=True)
                for _ in range(2):
                    final.estimates(banks,real,labels)
                banks['terminal'][0,0]=1.
                final.estimates(banks,real,labels)
            stack.enter_context(patch.object(final,'execute',side_effect=replay))
            self.assertEqual(reader.verify_archive(plot,SimpleNamespace(values={})),([],[],{}))
            self.assertEqual(implementation.stat().st_mtime_ns,before)
            self.assertEqual(estimate.call_count,2)
            register.assert_called_once()


class FinalChart(TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.tmp = Path(self.stack.enter_context(TemporaryDirectory()))
        self.root = self.tmp/'flux/terminal_gain_final5000_v1'
        self.manifest = self.tmp/'final.json'
        self.stack.enter_context(patch.object(plot,'ROOT',self.tmp))
        self.stack.enter_context(patch.object(final,'OUT',self.root))
        self.stack.enter_context(patch.object(final.common,'MANIFEST',self.manifest))
        self.verify = self.stack.enter_context(patch.object(reader,'verify_archive'))
        self.rows = [dict(id=f'fixture-{i}',category=str(i%10),seed=i) for i in range(5000)]
        self.timed = [dict(id=f'timed-{i}',category=str(i%10),seed=5000+i) for i in range(13)]
        self.metrics = SimpleNamespace(values={})

    def write(self, name, data):
        path = self.root/name
        save(path,data)
        return plot.digest(path)

    def file(self,path,payload):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(payload.encode())
        return dict(path=plot.rel(path),sha256=plot.digest(path))

    def archive(self, gate='promoted', reuse_static=False):
        save(self.manifest,self.rows)
        group = final.objhash(final.groups(self.rows).tolist())
        manifest = plot.digest(self.manifest)
        calls = dict(unit=['custom_unit']*4,terminal=['custom_unit']*3+['frozen_terminal_fit'],
                     static=['original_static_fit']*4,official=['released_unit']*4)
        spec = dict(n=5000,batch_size=1,model='FLUX.1-schnell',role_order=final.ARMS,steps=4,resolution=1024,
                    final_manifest_sha256=manifest,groups_sha256=group,static=[.96875,1.],calls=calls,
                    checkpoint=sha('checkpoint'),custom_state=sha('custom'),timing=dict(timed_rows_sha256=final.objhash(self.timed)))
        self.verify.return_value = self.rows,self.timed,spec
        proto_sha = self.write('protocol.json',spec)
        impl_sha = self.write('implementation.json',dict(protocol_sha256=proto_sha))
        promoted = gate=='promoted'
        packed = {a:sha('packed '+a) for a in final.ARMS}
        selection = dict(advance=promoted, gate_status='closed_unit' if gate=='unit' else 'measured',
                         validation_n=0 if gate=='unit' else 400,physical=packed,selected=[1.,1.] if gate=='unit' else [.9375,1.],
                         static=spec['static'],implementation_sha256=impl_sha)
        sel_sha = self.write('selection.json',selection)
        done = dict(n=0 if not promoted else 5000,status='measured' if promoted else 'not_advanced',advance=promoted,
                    implementation_sha256=impl_sha,protocol_sha256=proto_sha,selection_sha256=sel_sha,
                    new_quality_images=0,reused_quality_images=0,new_timing_calls=0)
        if not promoted:
            self.write('completion.json',done)
            return
        reused = dict(unit='custom_unit',official='official')
        if reuse_static:
            reused['static']='selected'
        fresh = [a for a in final.ARMS if a not in reused]
        donor = self.tmp/'common'
        ref = self.file(donor/'ref.npz','fixture reference feature bytes')
        ref['array_sha256'] = sha('reference array')
        proofs = {}
        new = {}
        for a in final.ARMS:
            if a in reused:
                proofs[a] = dict(donor_role=reused[a],gains=spec['static'] if a=='static' else [1.,1.],
                                 feature=self.file(donor/(reused[a]+'.npz'),a))
            else:
                new[a] = dict(feature=self.file(self.root/'ordinary/features'/(a+'.npz'),a))
        self.route = dict(selection_sha256=sel_sha,reused=reused,fresh=fresh,arms=proofs,reference=ref)
        route_sha = self.write('source_route.json',self.route)
        run = self.write('execution.json',dict(ordered_rows_sha256=final.objhash(self.rows),
                         timing_rows_sha256=final.objhash(self.timed),source_route_sha256=route_sha,selection_sha256=sel_sha,physical=packed))
        seconds = dict(unit=.48,terminal=.50,static=.51,official=.49)
        clock = dict(run=run,warmup=3,timed=10,order=final.ordinary.timing_order(self.timed,final.ARMS),median_seconds=seconds,
                     samples={a:[dict(id=r['id'],seed=r['seed'],seconds=v) for r in self.timed[3:]] for a,v in seconds.items()})
        time_sha = self.write('latency.json',clock)
        # Small feature-space estimates exercise the producer's full and deleted covariance FIDs.
        rng = np.random.default_rng(2026)
        y = rng.normal(size=(80,3))
        banks = {a:rng.normal(loc=i*.03,size=y.shape) for i,a in enumerate(final.ARMS)}
        numeric = final.estimates(banks,y,np.arange(80)%10)
        done.update(new_quality_images=5000*len(fresh),reused_quality_images=5000*len(reused),new_timing_calls=52)
        work = {k:done[k] for k in ('new_quality_images','reused_quality_images','new_timing_calls')}
        self.score = dict(n=5000,roles=final.ARMS,selected=selection['selected'],static=spec['static'],physical=packed,
                          final_manifest_sha256=manifest,groups_sha256=group,run=run,source_route_sha256=route_sha,
                          selection_sha256=sel_sha,fresh=fresh,reused=reused,fresh_proofs=dict(features=new),
                          feature_sha256=dict({a:p['feature']['sha256'] for a,p in (proofs|new).items()},reference=ref['sha256']),
                          median_seconds=seconds,latency_sha256=time_sha,work=work,**numeric)
        done.update(run=run,confirmation_sha256=self.write('confirmation.json',self.score),latency_sha256=time_sha)
        self.write('completion.json',done)

    def collect(self):
        points,terms,pending,rejected=[],[],[],[]
        self.audit = reader.collect(plot,self.metrics,points,terms,pending,rejected)
        return points,terms,pending,rejected

    def test_pending_never_opens_final_scores(self):
        self.write('confirmation.json',{'unsealed':True})
        with patch.object(plot,'read',side_effect=AssertionError('opened pending final')):
            points,terms,pending,rejected=self.collect()
        self.assertEqual((points,terms,rejected),([],[],[]))
        self.assertEqual(pending[0]['missing'],[plot.rel(self.root/'completion.json')])
        self.verify.assert_not_called()

    def test_closed_unit_and_failed_400_have_no_final_points(self):
        for gate in ('unit','holdout'):
            with self.subTest(gate=gate):
                self.archive(gate)
                points,terms,pending,rejected=self.collect()
                self.assertEqual((points,terms,pending),([],[],[]))
                self.assertEqual((rejected[0]['status'],rejected[0]['n'],rejected[0]['new_timing_calls']),('not_advanced',0,0))
                self.assertEqual(rejected[0]['validation_n'],0 if gate=='unit' else 400)

    def test_two_and_three_reused_controls_keep_their_actual_banks_and_final_timing(self):
        for reuse_static in (False,True):
            with self.subTest(reuse_static=reuse_static):
                self.archive(reuse_static=reuse_static)
                points,terms,pending,rejected=self.collect()
                self.assertEqual((pending,rejected),([],[]))
                self.assertEqual([r['method'] for r in points],final.ARMS)
                self.assertEqual({(r['count'],r['calls'],r['steps'],r['protocol']) for r in points},{(5000,10,4,reader.PANEL)})
                for r in points:
                    a=r['method']
                    self.assertEqual(r['feature_sha256'],plot.digest(self.tmp/r['feature_path']))
                    self.assertEqual(r['fid'],self.score['scores'][a]['fid'])
                    self.assertEqual(r['seconds'],self.score['median_seconds'][a])
                    self.assertEqual(r['timing_source'],plot.rel(self.root/'latency.json'))
                    reused=self.route['reused'].get(a)
                    expected='common/'+reused+'.npz' if reused else plot.rel(self.root/'ordinary/features'/(a+'.npz'))
                    self.assertEqual((r['feature_path'],json.loads(r['parameters_json'])['donor_role']),(expected,reused))
                self.assertEqual([t['baseline'] for t in terms if t['primary']],['static'])
                self.assertEqual(len(terms),3)
                for term in terms:
                    src=self.score['contrasts'][term['contrast']]
                    self.assertEqual((term['difference'],term['approximate_t95']),(src['delta'],src['approximate_t95']))
                self.assertEqual(self.audit['new_quality_images'],5000*(1 if reuse_static else 2))
                self.assertEqual(self.audit['new_timing_calls'],52)

    def test_reject_wrong_donor_bytes(self):
        self.archive()
        (self.tmp/self.route['arms']['unit']['feature']['path']).write_bytes(b'wrong donor')
        with self.assertRaisesRegex(ValueError,'feature'):
            self.collect()

    def test_stale_gate_hash_cannot_publish(self):
        self.archive()
        selection=plot.read(self.root/'selection.json')
        self.write('selection.json',dict(selection,selected=[1.,1.]))
        with self.assertRaisesRegex(ValueError,'decision'):
            self.collect()

    def test_paired_intervals_are_tied_to_all_deleted_scores(self):
        self.archive()
        self.score['contrasts']['terminal_minus_static']['approximate_t95'][0]-=.06
        done=plot.read(self.root/'completion.json')
        self.write('completion.json',dict(done,confirmation_sha256=self.write('confirmation.json',self.score)))
        with self.assertRaisesRegex(ValueError,'paired'):
            self.collect()

    def test_mismatched_timed_seeds_fail_with_current_hashes(self):
        self.archive()
        clock=plot.read(self.root/'latency.json')
        clock['samples']['terminal'][2]['seed']+=1
        sha=self.write('latency.json',clock)
        report=self.write('confirmation.json',dict(self.score,latency_sha256=sha))
        done=plot.read(self.root/'completion.json')
        self.write('completion.json',dict(done,latency_sha256=sha,confirmation_sha256=report))
        with self.assertRaisesRegex(ValueError,'timing'):
            self.collect()

    def test_main_priority_and_render_paired_differences(self):
        self.archive()
        points,terms,_,_=self.collect()
        old=dict(points[0],protocol='unified_native5000')
        self.assertEqual(panel_rows([old,*points[:-1]],'flux'),[old])
        self.assertEqual(panel_rows([old,*points],'flux'),points)
        with self.assertRaisesRegex(ValueError,'paired'):
            draw(points,self.tmp,plot.STYLE,paired=terms[:-1])
        draw(points,self.tmp,plot.STYLE,paired=terms)
        plot.render(points,terms,self.tmp)
        for name in ('fid_latency','fid_latency_main'):
            for suffix in ('png','pdf'):
                self.assertGreater((self.tmp/f'{name}.{suffix}').stat().st_size,1000)
        with (self.tmp/'fid_latency_main.csv').open() as stream:
            table={r['method']:r for r in csv.DictReader(stream)}
        self.assertEqual(set(table),set(final.ARMS))
        self.assertEqual(table['terminal']['terminal_minus_method_fid'],'')
        for q in terms:
            row=table[q['baseline']]
            self.assertEqual(float(row['terminal_minus_method_fid']),q['difference'])
            self.assertEqual([float(row[k]) for k in ('paired_t95_lo','paired_t95_hi')],q['approximate_t95'])

    def test_different_common_reference_recomputes_both_centers_and_intervals(self):
        self.archive()
        points,terms,_,_=self.collect()
        rng=np.random.default_rng(129)
        real=rng.normal(size=(80,3))
        matrices={a:rng.normal(i*.1,1,size=real.shape) for i,a in enumerate(final.ARMS)}
        cohort=[dict(id=str(i),category='one') for i in range(80)]
        labels=final.groups(cohort)
        for r in points:
            r['fid']=fid_terms(matrices[r['method']],real)['fid']
        def read_bank(_,path,h,ids):
            self.assertEqual(len(ids),80)
            a=next(r['method'] for r in points if r['feature_path']==path)
            return h,matrices[a]
        paired=reader.common_contrasts(plot,self.metrics,points,terms,cohort,real,sha('different array'),read_bank)
        expected=final.estimates(matrices,real,labels)['contrasts']
        for p in paired:
            self.assertEqual(p['reference'],'common_array_recomputed')
            self.assertEqual(p['difference'],expected[p['contrast']]['delta'])
            self.assertEqual(p['approximate_t95'],expected[p['contrast']]['approximate_t95'])

    def test_common_main_displays_same_session_quartet_and_keeps_older_sources(self):
        f=common_fixtures.CommonNative()
        f.setUp()
        self.addCleanup(f.doCleanups)
        prior={model:f.normalized(model,'measured') for model in common.STEPS}
        rows=[]
        markers=common.collect(plot,f.fid,rows)
        canonical=f.pixart(rows)
        packed={a:sha('packed '+a) for a in final.ARMS}
        controls=prior['flux']['roles']
        source={'unit':controls['custom_unit'],'official':controls['official']}
        for a,i in (('static',3),('terminal',4)):
            source[a]=f.role(f.results/'flux/terminal fixture',a,i,canonical)
        scores=f.js('flux/confirmation.json',{'fixture':True})
        clock=f.js('flux/latency.json',{'fixture clock':True})
        quartet=[]
        for a in final.ARMS:
            role=source[a]
            r=f.row('flux',a,role,reader.PANEL)
            r.update(label=reader.DISPLAY[a][0],score_source=plot.rel(scores),score_sha256=plot.digest(scores),
                     timing_source=plot.rel(clock),timing_sha256=plot.digest(clock),
                     parameters_json=json.dumps(dict(physical=packed[a],reference_array_sha256=common.matrix_sha(f.arrays[canonical]))))
            quartet.append(r)
        numeric={r['method']:f.fid.fid((None,f.arrays[f.root/r['feature_path']]),(None,f.arrays[canonical])) for r in quartet}
        terms=[]
        for a in reader.CONTROLS:
            delta=numeric['terminal']-numeric[a]
            terms.append(dict(model='flux',protocol=reader.PANEL,contrast='terminal_minus_'+a,candidate='terminal',
                              baseline=a,difference=delta,approximate_t95=[delta-.1,delta+.1],source_sha256=plot.digest(scores)))
        self.assertTrue(common.publish(plot,f.fid,rows+quartet,markers,f.output,plot.STYLE,[],paired=terms))
        out=f.output/'common_final5000'
        result=plot.read(out/'sources.json')
        self.assertEqual(len(result['points']),len(rows)+4)
        self.assertTrue(all(t['reference']=='same_array' for t in result['flux_terminal5000_paired']))
        with (out/'fid_latency_main.csv').open() as stream:
            shown=[r for r in csv.DictReader(stream) if r['model']=='flux']
        self.assertEqual({r['method'] for r in shown},set(final.ARMS))
        self.assertEqual({r['timing_source'] for r in shown},{plot.rel(clock)})
        full=f.role(f.results/'flux/bf16 fixture','bf16',5,canonical)
        full_row=dict(f.row('flux','bf16',full,common.BF16_PANEL),style='bf16',label='BF16')
        self.assertTrue(common.publish(plot,f.fid,[*rows,*quartet,full_row],markers,f.output,plot.STYLE,[],paired=terms))
        with (out/'fid_latency_main.csv').open() as stream:
            shown=[r for r in csv.DictReader(stream) if r['model']=='flux']
        native=[r for r in shown if r['source_protocol']==reader.PANEL]
        bf16,=[r for r in shown if r['source_protocol']==common.BF16_PANEL]
        self.assertEqual({r['method'].split('/')[-1] for r in native},set(final.ARMS))
        self.assertEqual(len({r['common_timing_session'] for r in native}),1)
        self.assertNotEqual(native[0]['common_timing_session'],bf16['common_timing_session'])
        self.assertEqual(float(bf16['fid']),full['fid'])
        self.assertEqual({r['method'].split('/')[-1] for r in native if r['terminal_minus_method_fid']},set(reader.CONTROLS))


if __name__=='__main__':
    main()
