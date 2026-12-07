"""Exercise the two independent fused SANA publications on a tiny feature dimension and 5,000 rows."""
import csv
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import plot_common_native_final as common
import plot_deployment_summary as summary
import plot_fid_latency as plot
import plot_sana_fused_final as fused
import test_plot_common_native_final as fixtures

SOURCE = plot.RESULTS/'sana'


class Fused(unittest.TestCase):
    def setUp(self):
        self.f = f = fixtures.CommonNative()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.p = f.results/'sana'/fused.FOLDERS[fused.PUBLIC]
        self.b = f.results/'sana'/fused.FOLDERS[fused.REBUILT]
        self.rows = [dict(r, category=str(i%10)) for i,r in enumerate(plot.read(f.manifest))]
        self.js(f.manifest,self.rows)
        self.js(f.protocol,dict(files=dict(final_manifest=f.proof(f.manifest))))
        f.raw = np.linspace(-1,1,5000,dtype=np.float32)[:,None]
        def one_dimensional_fid(x,y):
            a,b = [v[1].astype(np.float64) for v in (x,y)]
            return float((a.mean()-b.mean())**2+(a.std(ddof=1)-b.std(ddof=1))**2)
        f.fid = SimpleNamespace(fid=one_dimensional_fid, values={})
        self.group = fused.groups(self.rows)
        self.shared = dict(n=5000,model='SANA-1.6B',manifest_sha256=plot.digest(f.manifest),
                      ordered_rows_sha256=fused.objhash(self.rows),common_protocol_sha256=plot.digest(f.protocol),
                      reference_sha256=fused.objhash([f.image_sha]*5000),group_assignments_sha256=fused.objhash(self.group.tolist()))
        self.features = {}
        # Only shrink the Inception dimension. Keep hashing, policy, receipts, row order and scorer validation live.
        def feature_data(path):
            with np.load(path,allow_pickle=False) as a:
                return a['ids'],a['features'],json.loads(str(a['provenance']))
        f.stack.enter_context(patch('compare_flux_supervisors.feature_data',side_effect=feature_data))
        for folder,files in [('public_bias_fid_v1',['protocol','selection','confirmation','completion']),
                             ('exact_bias_fid_v1',['binding','selection','completion'])]:
            for name in files:
                source=SOURCE/folder/(name+'.json')
                f.file('results/sana/'+folder+'/'+source.name,source.read_bytes())
            dev=f.results/'sana'/folder
            self.mark(dev,'verified.sha256' if folder.startswith('public') else 'completion.verified.sha256')

    def js(self,path,value):
        return self.f.js(plot.rel(path),value)

    def mark(self,root,name='verified.sha256'):
        path=root/'completion.json'
        (root/name).write_text(plot.digest(path)+'  '+plot.rel(path)+'\n')

    def release(self,overlay=False):
        root = self.p
        spec = dict(plot.read(SOURCE/root.name/'protocol.json'),**self.shared)
        self.js(root/'protocol.json',spec)
        dev=root.parent/'public_bias_fid_v1'
        d=plot.read(SOURCE/root.name/'decision.json')
        d.update(protocol_sha256=plot.digest(root/'protocol.json'))
        if overlay:
            quality=plot.read(dev/'confirmation.json')
            pair=quality['selected_minus_stock']['full']
            pair['candidate']['fid']=pair['original']['fid']-1.
            self.js(dev/'confirmation.json',quality)
            self.js(dev/'completion.json',dict(plot.read(dev/'completion.json'),confirmation_sha256=plot.digest(dev/'confirmation.json')))
            self.mark(dev)
            d.update(delta400=-1., advance=True,arms=['stock',d['winner']],confirmation_sha256=plot.digest(dev/'confirmation.json'),
                     completion_sha256=plot.digest(dev/'completion.json'), physical={a:plot.read(dev/'protocol.json')['physical'][a]
                                          for a in ['stock',d['winner']]})
        self.js(root/'decision.json',d)
        args=dict(decision_sha256=plot.digest(root/'decision.json'),arms=d['arms'],physical=d['physical'])
        run,hashes,stats,clock=self.inputs(root,spec,args)
        self.js(root/'confirmation.json',dict(n=5000,run=run,**args,median_seconds=clock['median_seconds'],
                feature_sha256=hashes,order_sha256=self.order(d['arms']),rows_sha256='receipts',latency_sha256=plot.digest(root/'latency.json'),statistics=stats))
        self.finish(root,run,unique_arms=len(d['arms']))

    def order(self,arms):
        return fused.objhash(fused.orders(self.rows,arms,'masked-kv/ordinary'))

    def inputs(self,root,spec,args):
        ex=dict(protocol_sha256=plot.digest(root/'protocol.json'),gpu=spec['gpu'],embeddings_sha256='embedding',
                references_sha256=spec['reference_sha256'],**args)
        self.js(root/'execution.json',ex)
        run=plot.digest(root/'execution.json')
        arms=ex['arms']
        samples={a:[dict(id=r['id'],seed=r['seed'],seconds=1.+j) for r in self.rows[3:13]] for j,a in enumerate(arms)}
        clock=dict(run=run, warmup=3,timed=10,order=fused.timing_order(self.rows,arms),samples=samples,
                   median_seconds={a:vals[0]['seconds'] for a,vals in samples.items()})
        self.js(root/'latency.json',clock)
        hashes={}
        for a in ['reference',*arms]:
            shift={'reference':0,'stock':1,'early':1.5,'zero':.9,'half':.8}[a]
            x=(self.f.raw+shift).astype(np.float32)
            path=root/'ordinary/features'/(a+'.npz')
            path.parent.mkdir(parents=True,exist_ok=True)
            meta=dict(spec['scorer'], run=run,source=a,ordered_receipts_sha256='receipts',
                      image_hashes=[self.f.image_sha if a=='reference' else a]*5000)
            np.savez(path,ids=self.f.ids,features=x,provenance=json.dumps(meta))
            self.features[a]=self.f.arrays[path]=x
            hashes[a]=plot.digest(path)
        banks={a:self.features[a] for a in arms}
        if root==self.b:
            banks['released']=self.features['stock']
        real=self.features['reference']
        stats=dict(scores=fused.gaussian_scores(banks,real,slice(None)))
        if len(arms)>1:
            drops=[fused.gaussian_scores(banks,real,self.group!=i) for i in range(10)]
            def pair(a,b):
                delta=stats['scores'][a]['fid']-stats['scores'][b]['fid']
                ds=[s[a]['fid']-s[b]['fid'] for s in drops]
                se,ci=fused.interval(delta,ds)
                return dict(delta=delta,deleted=ds,se=se,approximate_t95=ci)
            if root==self.b:
                stats.update(deleted_scores=drops,contrasts={a+'_minus_'+b:pair(a,b) for a,b in fused.PAIRS})
            else:
                c=pair(arms[1],'stock')
                stats.update(deleted=drops,contrast=dict(delta=c['delta'],approximate_t95=c['approximate_t95'],delete_group_se=c['se']))
        return run,hashes,stats,clock

    def finish(self,root,run,**fields):
        self.js(root/'completion.json',dict(status='measured',n=5000,run=run,confirmation_sha256=plot.digest(root/'confirmation.json'),
                                           latency_sha256=plot.digest(root/'latency.json'),**fields))
        self.mark(root)

    def rebuilt(self):
        root=self.b
        release=self.p
        spec=dict(plot.read(SOURCE/root.name/'protocol.json'),**self.shared)
        spec.update(stock_protocol_sha256=plot.digest(release/'protocol.json'),stock_decision_sha256=plot.digest(release/'decision.json'))
        self.js(root/'protocol.json',spec)
        source=plot.read(release/'confirmation.json')
        donor_sha=plot.digest(release/'completion.json')
        args=dict(arms=['zero','half'],physical={a:spec['physical'][a] for a in spec['arms']},donor_completion_sha256=donor_sha)
        run,hashes,stats,clock=self.inputs(root,spec,args)
        external=dict(stock_completion_sha256=donor_sha,run=source['run'],embeddings_sha256='embedding',feature_sha256=source['feature_sha256'],
                      score=source['statistics']['scores']['stock'],seconds=source['median_seconds']['stock'],
                      clock=plot.rel(release/'latency.json'),latency_sha256=source['latency_sha256'])
        ordinary=dict(n=5000, run=run,feature_sha256=hashes,ordered_receipts_sha256='receipts',order_sha256=self.order(args['arms']),
                      scores={a:stats['scores'][a] for a in args['arms']})
        self.js(root/'confirmation.json',dict(n=5000,run=run,physical=spec['physical'],manifest_sha256=spec['manifest_sha256'],
            groups_sha256=spec['group_assignments_sha256'],external=external,ordinary=ordinary,statistics=stats,new_images=10000,
            rebuilt_timing=dict(seconds=clock['median_seconds'],clock=plot.rel(root/'latency.json'),sha256=plot.digest(root/'latency.json'))))
        self.finish(root,run,stock_completion_sha256=donor_sha)

    def collect(self):
        points,contrasts,pending=[],[],[]
        self.audit=fused.collect(plot,self.f.fid,points,contrasts,pending)
        return points,contrasts,pending

    def test_no_verified_result_does_not_read_partials(self):
        self.f.file(plot.rel(self.p/'completion.json'),b'invalid')
        self.f.file(plot.rel(self.b/'confirmation.json'),b'invalid')
        points,contrasts,pending=self.collect()
        self.assertEqual((points,contrasts,len(pending)),([],[],2))
        self.f.file(plot.rel(self.b/'verified.sha256'),b'invalid')
        with self.assertRaisesRegex(ValueError,'without its released donor'):
            self.collect()

    def test_overlay_and_archive_changes(self):
        self.release(overlay=True)
        rows,paired,pending=self.collect()
        self.assertEqual([r['method'] for r in rows],['stock','early'])
        self.assertEqual([d['contrast'] for d in paired],['early_minus_stock'])
        self.assertEqual(len(pending),1)
        summary.draw(rows,self.f.output,plot.STYLE,paired=paired)
        path=self.p/'ordinary/features/early.npz'
        path.write_bytes(path.read_bytes()+b'changed')
        with self.assertRaisesRegex(ValueError,'checksum mismatch'):
            self.collect()

    def test_rebuilt_clock_or_donor_cohort_change_rejected(self):
        self.release()
        self.rebuilt()
        report=plot.read(self.b/'confirmation.json')
        end=plot.read(self.b/'completion.json')
        for field,value in [('stock_completion_sha256','wrong'),('clock',plot.rel(self.b/'latency.json'))]:
            self.js(self.b/'confirmation.json',dict(report,external=dict(report['external'],**{field:value})))
            self.finish(self.b,report['run'],stock_completion_sha256=end['stock_completion_sha256'])
            with self.assertRaisesRegex(ValueError,'donor or clock'):
                self.collect()
        self.js(self.b/'confirmation.json',report)
        self.finish(self.b,report['run'],stock_completion_sha256=end['stock_completion_sha256'])
        (self.b/'latency.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'clock'):
            self.collect()

    def test_all_families_before_after_release_and_rebuilt(self):
        f=self.f
        parent=[]
        for model in common.STEPS:
            f.normalized(model,'measured')
        markers=common.collect(plot,f.fid,parent)
        canonical=f.pixart(parent)
        target=f.output/'common_final5000'
        self.f.file(plot.rel(self.b/'confirmation.json'),b'unfinished')
        for stage in (0,1,2):
            if stage==1:
                self.release()
            if stage==2:
                self.rebuilt()
            points,contrasts,_=self.collect()
            with self.subTest(stage=stage):
                self.assertTrue(common.publish(plot,f.fid,parent+points,markers,f.output,plot.STYLE,[],paired=contrasts))
                report=plot.read(target/'sources.json')
                self.assertEqual(len(report['points']),len(parent)+len(points))
                with (target/'fid_latency_main.csv').open() as stream:
                    csv_rows=list(csv.DictReader(stream))
                self.assertEqual({r['model'] for r in csv_rows},set(summary.STUDIES))
                final=[r for r in csv_rows if r.get('source_protocol') in fused.TITLES]
                self.assertEqual(len(final),(0,1,3)[stage])
                self.assertFalse(any(r.get('speedup_vs_bf16') for r in final))
                if stage==2:
                    self.assertEqual(len({r['common_timing_session'] for r in final}),2)
                    self.assertEqual(len(report['sana_fused5000_paired']),3)
                    self.assertTrue(all(d['reference']=='same_array' for d in report['sana_fused5000_paired']))
                    half=next(r for r in final if r['method'].endswith('/half'))
                    self.assertAlmostEqual(float(half['minus_zero_fid']),contrasts[0]['difference'])
                    self.assertIn('minus_released_fid',half)
                    with self.assertRaisesRegex(ValueError,'Missing verified'):
                        common.publish(plot,f.fid,parent+points[:-1],markers,f.output,plot.STYLE,[],paired=contrasts)
                    self.assertIn(f"{contrasts[0]['difference']:+.4f}",fused.markdown(self.audit)[0])
                    plot.render(points,contrasts,f.output)
                    summary.draw(points,f.output,plot.STYLE,paired=contrasts)
        f.arrays[canonical]=f.raw+.125
        common.publish(plot,f.fid,parent+points,markers,f.output,plot.STYLE,[],paired=contrasts)
        moved=plot.read(target/'sources.json')['sana_fused5000_paired']
        self.assertTrue(all(d['reference']=='common_array_recomputed' for d in moved))
        self.assertNotAlmostEqual(moved[0]['difference'],contrasts[0]['difference'])
