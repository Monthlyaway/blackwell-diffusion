"""Exercise promoted and closed midpoint cohorts in the four-model chart."""
import csv
import json
import unittest

import numpy as np

import plot_deployment_summary as deployment
import plot_fid_latency as plot
import plot_sana_head_common as common
import test_plot_sana_head_common as head_fixture
import test_plot_sana_midpoint_final as midpoint_fixture


class CommonMidpointDisplay(unittest.TestCase):
    def setUp(self):
        self.head = head_fixture.PromotedHeadDisplay()
        self.head.setUp()
        self.addCleanup(self.head.doCleanups)
        self.f = self.head.f
        self.root = self.f.results/'sana/midpoint_history_final5000_v1'
        # Both promotions inherit the same stock generation in this fixture.
        m = self.midpoint = midpoint_fixture.MidpointFinalReport()
        m.base, m.rows, m.labels = self.f.root, self.head.cohort, self.head.labels
        m.out, m.parent, m.donor = self.root, self.root.parent/'midpoint_history_image_fid_v1', self.head.donor
        m.common, m.source_plan = self.f.results/'registration', self.f.results/'midpoint-base-plan'
        self.addCleanup(m.doCleanups)

    def promoted(self):
        m, f, h = self.midpoint, self.f, self.head
        m.decision()
        release, _, _ = h.pub
        a = m.choice['selected']
        stock = f.arrays[f.root/release['feature_path']]
        delta = (.5 + .06*h.labels)[:,None]
        candidate = f.raw+delta
        paths = {'stock':f.root/release['feature_path'], a:f.features(plot.rel(self.root/'ordinary/features'/(a+'.npz')),candidate)}
        banks = {'stock':stock, a:candidate}
        score = common.gaussian_scores(banks,f.raw,slice(None))
        deleted = [common.gaussian_scores(banks,f.raw,h.labels!=i) for i in range(10)]
        seconds = {'stock':1.23, a:1.27}
        def file(name, value):
            return f.js(plot.rel(self.root/name),value)
        clock = file('latency.json', {'median_seconds':seconds})
        donor_sha = plot.digest(h.donor/'completion.json')
        report = dict(n=5000, selected=a, new_quality_images=5000,reused_stock_images=5000,
                      median_seconds=seconds, physical={a:m.choice['physical']}, schedule=m.choice['schedule'],
                      decision_sha256=m.choice_sha, clock_sha256=plot.digest(clock),
                      stock_donor=dict(stock_completion_sha256=donor_sha,feature_sha256={'stock':plot.digest(paths['stock'])}),
                      ordinary=dict(feature_sha256={a:plot.digest(paths[a])}),statistics=dict(scores=score,deleted_scores=deleted))
        path=file('confirmation.json',report)
        h.seal(self.root,dict(status='measured',n=5000,new_final_images=5000,reused_stock_images=5000,selected=a,
                             confirmation_sha256=plot.digest(path),clock_sha256=plot.digest(clock),decision_sha256=m.choice_sha,
                             stock_completion_sha256=donor_sha))
        diff=score[a]['fid']-score['stock']['fid']
        se,bounds=common.interval(diff,[v[a]['fid']-v['stock']['fid'] for v in deleted])
        pair=dict(model='sana',protocol=common.MIDPOINT,candidate=a,baseline='stock',contrast=a+'_minus_stock',primary=True,
                  difference=diff,approximate_t95=bounds,se=se,groups=10,group_hash=common.objhash(h.labels.tolist()),
                  source=plot.rel(path),source_sha256=plot.digest(path))
        points=[]
        params=json.loads(release['parameters_json'])
        for role in ('stock',a):
            physical=params['physical'] if role=='stock' else m.choice['physical']
            item=plot.Arm(paths[role],plot.digest(paths[role]),score[role]['fid'],
                          dict(seconds=[seconds[role]]*10,median_seconds=seconds[role]),
                          dict(params,physical=physical,generation_run=params['run'] if role=='stock' else 'midpoint-run'),
                          [role],role,'Stock midpoint' if role=='stock' else 'FD-fitted history','official' if role=='stock' else 'gain')
            row=plot.development_row('sana',common.MIDPOINT,item,5000,f.ids,plot.digest(f.manifest),20,path,clock,
                                     self.root/'decision.json')
            _,(row['fid_t95_lo'],row['fid_t95_hi'])=common.interval(item.fid,[v[role]['fid'] for v in deleted])
            points.append(row)
        return points,pair

    def csv_rows(self, output):
        with (output/'fid_latency_main.csv').open() as stream:
            return list(csv.DictReader(stream))

    def test_promoted_head_and_midpoint_each_keep_their_clock_and_paired_reference(self):
        points,pair=self.promoted()
        f,h=self.f,self.head
        native=[*h.pub,*points]
        deployment.draw(native,f.output,plot.STYLE,paired=[h.pair,pair])
        table=self.csv_rows(f.output)
        self.assertEqual([r['common_timing_session'] for r in table], ['T1','T2','T2','T3','T3'])
        self.assertEqual(len({r['feature_sha256'] for r in table if r['method'].endswith('stock')}),1)
        for shift in (0., .4):
            others = [r for r in h.other if r['model']!='pixart']
            f.pixart(others,reference=f.raw+shift)
            self.assertTrue(f.publish(others+native,h.markers,paired=[h.pair,pair]))
            dest=f.output/'common_final5000'
            chart=self.csv_rows(dest)
            sources=plot.read(dest/'sources.json')
            for protocol, raw, prefix in [(common.PANEL,h.pair,'head'),(common.MIDPOINT,pair,'midpoint')]:
                study=sources[protocol]
                self.assertEqual(study['paired']['reference'],'common_array_recomputed' if shift else 'same_array')
                shown={r['method'].split('/')[-1]:r for r in chart if r['source_protocol']==protocol}
                s=shown['stock']
                c=shown[raw['candidate']]
                self.assertEqual(c['timing_sha256'],s['timing_sha256'])
                self.assertEqual(c['common_timing_session'],s['common_timing_session'])
                self.assertAlmostEqual(float(c[prefix+'_minus_stock_fid']),float(c['fid'])-float(s['fid']))
                lo,hi=map(float,(c['fid_t95_lo'],c['fid_t95_hi']))
                np.testing.assert_allclose([lo,hi],study['absolute'][raw['candidate']])
                if shift:
                    self.assertNotAlmostEqual(float(c[prefix+'_minus_stock_fid']),raw['difference'])
            self.assertEqual(len({r['common_timing_session'] for r in chart if r['source_protocol'] in common.SERIES}),2)
            self.assertTrue((dest/'fid_latency_main.pdf').is_file())

    def test_closed_uses_development_reason_and_has_no_midpoint_final_rows(self):
        self.midpoint.decision(effect=-.25,ratio=1.08)
        self.midpoint.close()
        h,f=self.head,self.f
        self.assertTrue(f.publish(h.other+h.pub,h.markers,paired=[h.pair]))
        dest=f.output/'common_final5000'
        status=plot.read(dest/'sources.json')[common.MIDPOINT]
        self.assertEqual((status['status'],status['n'],status['new_timed_calls']),('closed',0,0))
        self.assertIn('latency ratio',status['reason'])
        self.assertFalse(any(r['source_protocol']==common.MIDPOINT for r in self.csv_rows(dest)))
        with self.assertRaisesRegex(ValueError,'Closed midpoint'):
            common.published_rows(plot,[dict(h.pub[0],protocol=common.MIDPOINT)],common.MIDPOINT)

    def test_midpoint_rejects_substituted_stock_or_paired_interval_and_skips_unverified(self):
        points,pair=self.promoted()
        h=self.head
        wrong_clock={k:h.pub[1][k] for k in ('timing_source','timing_sha256')}
        with self.assertRaisesRegex(ValueError,'clock'):
            deployment.panel_rows([*h.pub,*(dict(r,**wrong_clock) for r in points)],'sana')
        with self.assertRaisesRegex(ValueError,'donor'):
            common.published_rows(plot,[*h.pub,dict(points[0],feature_sha256='another bank'),points[1]],common.MIDPOINT,[pair])
        with self.assertRaisesRegex(ValueError,'paired FID'):
            bad=dict(pair,approximate_t95=pair['approximate_t95'][::-1])
            common.published_rows(plot,h.pub+points,common.MIDPOINT,[bad])
        (self.head.donor/'verified.sha256').unlink()
        self.assertIsNone(common.published_rows(plot,[],common.MIDPOINT))
        with self.assertRaisesRegex(ValueError,'verified stock donor'):
            common.published_rows(plot,h.pub+points,common.MIDPOINT)
        (self.root/'verified.sha256').unlink()
        self.assertIsNone(common.published_rows(plot,[],common.MIDPOINT))
        with self.assertRaisesRegex(ValueError,'Unverified'):
            common.published_rows(plot,h.pub+points,common.MIDPOINT)


if __name__=='__main__':
    unittest.main()
