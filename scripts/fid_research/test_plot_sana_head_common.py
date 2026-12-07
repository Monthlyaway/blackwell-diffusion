"""Synthetic common-reference and same-session display checks for a promoted original-wheel SANA head."""
import csv
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import plot_common_native_final as common
import plot_deployment_summary as deployment
import plot_fid_latency as plot
import plot_sana_head_common as head
import test_plot_common_native_final as fixtures


class PromotedHeadDisplay(unittest.TestCase):
    def setUp(self):
        f=self.f=fixtures.CommonNative()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.cohort=[dict(r,category=str(i%10)) for i,r in enumerate(plot.read(f.manifest))]
        f.js(plot.rel(f.manifest),self.cohort)
        f.js(plot.rel(f.protocol),dict(files=dict(final_manifest=f.proof(f.manifest))))
        f.raw=np.linspace(-1,1,5000,dtype=np.float32)[:,None]
        f.fid=SimpleNamespace(values={},fid=lambda a,b:head.gaussian_scores({'gen':a[1]},b[1],slice(None))['gen']['fid'])
        self.labels=head.groups(self.cohort)
        for model in common.STEPS:
            f.normalized(model,'measured')
        self.other=[]
        self.markers=common.collect(plot,f.fid,self.other)
        self.canonical=f.pixart(self.other)
        self.donor=f.results/'sana/public_bias_final5000_v1'
        self.target=f.results/'sana/public_velocity_final5000_v1'
        self.pub=self.make_points()

    def seal(self,root,end):
        f=self.f
        path=f.js(plot.rel(root/'completion.json'),end)
        f.file(plot.rel(root/'verified.sha256'),f'{plot.digest(path)}  {plot.rel(path)}\n'.encode())
        return plot.digest(path)

    def make_points(self):
        f=self.f
        d,h=self.donor,self.target
        params=dict(reference_array_sha256=common.matrix_sha(f.raw),physical='released')
        values={'stock':f.raw+2.+.03*self.labels[:,None],'late':f.raw+1.-.01*self.labels[:,None]}
        paths={a:f.features(plot.rel((d if a=='stock' else h)/'ordinary/features'/(a+'.npz')),v) for a,v in values.items()}
        def scores(mask):
            return {k:v['fid'] for k,v in head.gaussian_scores(values,f.raw,mask).items()}
        full=scores(slice(None))
        deleted=[scores(self.labels!=g) for g in range(10)]
        def delta(values):
            return values['late']-values['stock']
        se,t95=head.interval(delta(full),[delta(x) for x in deleted])
        donor_raw=f.js(plot.rel(d/'latency.json'),{'seconds':1.})
        donor_score=f.js(plot.rel(d/'confirmation.json'),dict(feature_sha256={'stock':plot.digest(paths['stock'])}))
        execution=f.js(plot.rel(d/'execution.json'),dict(physical={'stock':'released'},arms=['stock']))
        proof=self.seal(d,dict(n=5000,status='measured',run=plot.digest(execution),latency_sha256=plot.digest(donor_raw),
                              confirmation_sha256=plot.digest(donor_score)))
        manifest=plot.digest(f.manifest)
        sec=dict(stock=1.1,late=1.15)
        clock=f.js(plot.rel(h/'timing/session/latency.json'),{'seconds':sec})
        meta=dict(clock=str(clock.relative_to(h)),median_seconds=sec,sha256=plot.digest(clock))
        binding=f.js(plot.rel(h/'timing.json'),meta)
        plan=f.js(plot.rel(h/'protocol.json'),{'panel':{'manifest_sha256':manifest}})
        report=f.js(plot.rel(h/'confirmation.json'),dict(n=5000,selected='late',paired_timing=meta,timing_sha256=plot.digest(binding),
                stock_donor=dict(stock_completion_sha256=proof,feature_sha256={'stock':plot.digest(paths['stock'])}),
                ordinary=dict(feature_sha256={'late':plot.digest(paths['late'])}),median_seconds=sec,
                statistics=dict(scores={a:{'fid':v} for a,v in full.items()},
                                deleted=[{a:{'fid':v} for a,v in item.items()} for item in deleted])))
        self.seal(h,dict(n=5000,status='measured',selected='late',stock_completion_sha256=proof,
                        confirmation_sha256=plot.digest(report),latency_sha256=plot.digest(clock)))
        self.pair=dict(protocol=head.PANEL,model='sana',candidate='late',baseline='stock',contrast='late_minus_stock',primary=True,
                       difference=delta(full),approximate_t95=t95,se=se,groups=10,group_hash=head.objhash(self.labels.tolist()),
                       source=plot.rel(report),source_sha256=plot.digest(report))
        points=[]
        for protocol,method,latency,score,source,seconds in [(head.PUBLIC,'stock',donor_raw,donor_score,plan,1.),
                    (head.PANEL,'stock',clock,report,plan,sec['stock']),(head.PANEL,'late',clock,report,plan,sec['late'])]:
            arm=plot.Arm(paths[method],plot.digest(paths[method]),full[method],dict(seconds=[seconds]*10,median_seconds=seconds),
                         dict(params,physical='released' if method=='stock' else 'late',
                              run=plot.digest(execution),generation_run=plot.digest(execution) if method=='stock' else 'new'),
                         [method],method,method.title(),
                         'official' if method=='stock' else 'gain')
            row=plot.development_row('sana',protocol,arm,5000,f.ids,manifest,20,score,latency,source)
            if protocol==head.PANEL:
                _,(row['fid_t95_lo'],row['fid_t95_hi'])=head.interval(arm.fid,[d[method] for d in deleted])
            points.append(row)
        return points

    def test_missing_seal_never_reads_incomplete_final(self):
        (self.target/'verified.sha256').unlink()
        with patch.object(plot,'read',side_effect=AssertionError('partial final opened')):
            head.published_rows(plot,[self.pub[0]])
            with self.assertRaisesRegex(ValueError,'Unverified'):
                head.published_rows(plot,self.pub)

    def test_pending_final_leaves_existing_common_figure_unchanged(self):
        f=self.f
        (self.target/'verified.sha256').unlink()
        rows=[*self.other,self.pub[0]]
        def figure_hashes():
            self.assertTrue(common.publish(plot,f.fid,rows,self.markers,f.output,plot.STYLE,[]))
            return [plot.digest(f.output/'common_final5000'/('fid_latency_main.'+ext)) for ext in ('png','pdf','csv')]
        before=figure_hashes()
        (self.target/'confirmation.json').write_bytes(b'unfinished')
        self.assertEqual(figure_hashes(),before)

    def test_substituted_donor_clock_or_reference_fails(self):
        release,stock,candidate=self.pub
        for k,v in [('feature_path','non-donor'),('timing_sha256',release['timing_sha256']),('quality_manifest_sha256','other'),
                    ('parameters_json',json.dumps(dict(reference_array_sha256='other')))]:
            rows=[release,dict(stock,**{k:v}),candidate]
            with self.subTest(k=k),self.assertRaisesRegex(ValueError,'donor'):
                head.published_rows(plot,rows)
        with self.assertRaisesRegex(ValueError,'Missing promoted'):
            head.linked_arms([stock,candidate])
        for update in (dict(fid_t95_hi=99.),dict(parameters_json=json.dumps(dict(json.loads(stock['parameters_json']),
                                               generation_run='different generation')))):
            with self.subTest(update=update),self.assertRaisesRegex(ValueError,'donor'):
                head.published_rows(plot,[release,dict(stock,**update),candidate])

    def test_same_population_retimed_stock_survives_fallback_and_common_publication(self):
        f=self.f
        deployment.draw(self.pub,f.output,plot.STYLE,paired=[self.pair])
        with (f.output/'fid_latency_main.csv').open() as inp:
            fallback=list(csv.DictReader(inp))
        self.assertEqual([r['common_timing_session'] for r in fallback],['T1','T2','T2'])
        for movement in (0.,.42):
            f.arrays[self.canonical]=f.raw+movement
            self.assertTrue(common.publish(plot,f.fid,self.pub+self.other,self.markers,f.output,plot.STYLE,[],paired=[self.pair]))
            dest=f.output/'common_final5000'
            source=plot.read(dest/'sources.json')
            final=source['sana_velocity_head5000']
            self.assertEqual(final['paired']['reference'],'same_array' if not movement else 'common_array_recomputed')
            with (dest/'fid_latency_main.csv').open() as inp:
                chart=list(csv.DictReader(inp))
            points=[r for r in chart if r.get('source_protocol')==head.PANEL]
            source_stock,=[r for r in chart if r.get('source_protocol')==head.PUBLIC]
            latest=next(r for r in points if r['method'].endswith('/stock'))
            self.assertEqual(latest['feature_sha256'],source_stock['feature_sha256'])
            self.assertNotEqual(latest['common_timing_session'],source_stock['common_timing_session'])
            self.assertEqual({p['timing_sha256'] for p in points},{self.pub[1]['timing_sha256']})
            chosen=next(r for r in points if r['method'].endswith('/late'))
            self.assertAlmostEqual(float(chosen['head_minus_stock_fid']),float(chosen['fid'])-float(latest['fid']))
            if movement:
                self.assertNotAlmostEqual(float(chosen['head_minus_stock_fid']),self.pair['difference'])
                self.assertNotAlmostEqual(float(chosen['fid_t95_hi']),self.pub[-1]['fid_t95_hi'])
            for row in points:
                a=row['method'].split('/')[-1]
                self.assertEqual(final['absolute'][a],[float(row['fid_t95_lo']),float(row['fid_t95_hi'])])
            self.assertEqual((dest/'fid_latency_main.pdf').read_bytes()[:5],b'%PDF-')
        plot.render(self.pub,[self.pair],f.output)
        self.assertEqual((f.output/'fid_latency.png').read_bytes()[:8],b'\x89PNG\r\n\x1a\n')


if __name__=='__main__':
    unittest.main()
