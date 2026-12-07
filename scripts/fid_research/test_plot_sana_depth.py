"""CPU coverage for SANA depth plots, physical aliases, donor routing and same-session timing."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase,main
from unittest.mock import patch

import plot_fid_latency as plot
import plot_sana_depth as reader
from plot_deployment_summary import draw, panel_rows
from search_gains import record


class DepthCharts(TestCase):
    def setUp(self):
        self.ctx=ExitStack()
        self.addCleanup(self.ctx.close)
        self.root=Path(self.ctx.enter_context(TemporaryDirectory()))
        self.holdout=self.root/'depth'
        self.final=self.root/'final'
        self.masked=self.root/'donor'
        for mod,root in ((plot,self.root),(reader.confirm,self.holdout),(reader.final,self.final),(reader.final.masked,self.masked)):
            attr='ROOT' if mod is plot else 'OUT'
            self.ctx.enter_context(patch.object(mod,attr,root))

    def test_pending_and_no_generation(self):
        points,terms,pending,rejected=[],[],[],[]
        with patch.object(reader.confirm,'execute',side_effect=AssertionError('unexpected verification')),patch.object(reader.final,'run',side_effect=AssertionError('no finished gate')):
            reader.collect(plot,SimpleNamespace(values={}),points,terms,pending,rejected)
        self.assertEqual(points,[])
        self.assertEqual(terms,[])
        self.assertEqual(rejected,[])
        self.assertEqual({r['study'] for r in pending},{'depth','final'})

    def test_final_source_routing_resolves_actual_parent_arm_and_rejects_wrong_bytes(self):
        choice=dict(physical_arms=['baseline','selected'],physical={'baseline':'pbase','selected':'pwin'})
        route=dict(fresh=['selected'],reused={'baseline':'baseline'},
            donor=dict(kind='masked_final',physical={'baseline':'pbase'},source_arms={'baseline':'k0_v0'},feature_sha256={'baseline':'old'}))
        report=dict(feature_sha256={'baseline':'old','selected':'new','reference':'r'},fresh=dict(feature_sha256={'selected':'new','reference':'r'}))
        actual=reader.paths_for_final(self.final,route,choice,report)
        self.assertEqual(actual,{'baseline':self.masked/'ordinary/features/k0_v0.npz','selected':self.final/'ordinary/features/selected.npz'})
        route['donor']['physical']['baseline']='wrong'
        with self.assertRaisesRegex(ValueError,'donor'):
            reader.paths_for_final(self.final,route,choice,report)

    def test_source_route_rejects_duplicate_quality_source(self):
        route=dict(fresh=['a'],reused={'a':'p'},donor={})
        with self.assertRaisesRegex(ValueError,'Fresh and reused'):
            reader.paths_for_final(self.final,route,dict(physical_arms=['a']),dict(feature_sha256={'a':'a','reference':'r'}))

    def test_main_prioritizes_common_then_new_holdout_without_mixing_cohorts(self):
        def point(p,n):
            return dict(protocol=p,method='baseline',model='sana',count=n,quality_manifest_sha256=p,ids_sha256=p,
                        steps=20,resolution=1024,calls=10,fid=30.,seconds=.9)
        rows=[point('sana_joint400',400),point('sana_radius2000',2000),point(reader.HOLDOUT,400)]
        self.assertEqual(panel_rows(rows,'sana'),rows[-1:])
        rows.extend([point(reader.FINAL,5000),point('sana_masked_kv5000',5000)])
        self.assertEqual(panel_rows(rows,'sana'),[rows[-2]])

    def archive400(self):
        root=self.holdout
        manifest=root/'confirm400.json'
        rows=[dict(id=str(i),seed=i,category=str(i%10)) for i in range(400)]
        record(manifest,rows)
        folder=root/'confirm400'
        arms=['baseline','anchor','grouped']
        roles=dict(baseline='baseline',anchor='anchor',uniform='anchor',grouped='grouped',selected='grouped')
        packed={k:'packed-'+v for k,v in roles.items()}
        selection=root/'line_selection.json'
        record(selection,{'winner':'grouped_large'})
        assignment=dict(physical_arms=arms,roles=roles,physical=packed,points={k:[i]*5 for i,k in enumerate(arms)},
                        logical_winners={'selected':'grouped_large'})
        record(root/'confirmation_assignment.json',assignment)
        paths={a:folder/'features'/(a+'.npz') for a in arms}
        for i,f in enumerate(paths.values()):
            f.parent.mkdir(exist_ok=True,parents=True)
            f.write_bytes(bytes([i]))
        seconds={'baseline':.91,'anchor':.92,'grouped':.9}
        clock=dict(run='r',warmup=3,timed=10,median_seconds=seconds,order=reader.final.masked.timing_order(rows,arms),
                   samples={a:[dict(id=r['id'],seed=r['seed'],seconds=seconds[a]) for r in rows[3:13]] for a in arms})
        record(folder/'latency.json',clock)
        report=dict(n=400,physical=packed,roles=roles,scores={'baseline':{'fid':100.},'anchor':{'fid':99.},'grouped':{'fid':98.}},
                    feature_sha256={a:plot.digest(f) for a,f in paths.items()},run='r',median_seconds=seconds,
                    assignment_sha256=plot.digest(root/'confirmation_assignment.json'),selection_sha256=plot.digest(selection),
                    latency_sha256=plot.digest(folder/'latency.json'),groups_sha256=reader.confirm.objhash(reader.confirm.groups(rows).tolist()),
                    contrasts={'selected_minus_baseline':{'full':{'delta':{'fid':-2.}},'intervals':{'fid':{'approximate_t95':[-4.1,.1]}}}})
        record(root/'confirmation.json',report)
        done=dict(n=400,status='measured',run='r',selection_sha256=report['selection_sha256'],latency_sha256=report['latency_sha256'],
                  confirmation_sha256=plot.digest(root/'confirmation.json'))
        record(root/'completion.json',done)
        return [plot,reader.HOLDOUT,root,folder,manifest,selection,assignment,report,done,paths]

    def test_panel_maps_aliases_and_publishes_correct_ordinary_clock_and_contrasts(self):
        args=self.archive400()
        points,terms=[],[]
        reader.publish(*args,points,terms)
        self.assertEqual(len(points),3)
        self.assertEqual({r['timing_source'] for r in points},{'depth/confirm400/latency.json'})
        score={r['method']:r for r in points}
        self.assertIn('FID160 pick',score['grouped']['label'])
        self.assertEqual(terms[0]['difference'],-2.)
        self.assertEqual(terms[0]['primary'],True)
        self.assertEqual([r['calls'] for r in points],[10]*3)
        args[-1]['grouped'].write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'feature'):
            reader.publish(*args,[],[])

    def test_reused_final_features_keep_the_new_final_timing_and_both_figures_render(self):
        root=self.final
        manifest=self.root/'common5000.json'
        rows=[dict(id=str(i),seed=i,category=str(i%10)) for i in range(5000)]
        record(manifest,rows)
        a,b,c='baseline','anchor','selected'
        arms=[a,b,c]
        physical={n:'sha-'+n for n in arms}
        roles={n:n for n in arms}
        assignment=dict(physical_arms=arms,physical=physical,roles=roles,points={n:[i]*5 for i,n in enumerate(arms)},
                        logical_winner='grouped_small',advance=True)
        select=root/'selection.json'
        record(select,assignment)
        paths={a:self.masked/'ordinary/features/k0_v0.npz',b:self.masked/'ordinary/features/k4_v0.npz',
               c:root/'ordinary/features/selected.npz'}
        for i,path in enumerate(paths.values()):
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(bytes([i]))
        h={n:plot.digest(f) for n,f in paths.items()}
        route=dict(fresh=[c],reused={a:'baseline',b:'parent'},donor=dict(kind='masked_final',
                   source_arms={'baseline':'k0_v0','parent':'k4_v0'},physical={'baseline':physical[a],'parent':physical[b]},
                   feature_sha256={'baseline':h[a],'parent':h[b]}))
        record(root/'source_route.json',route)
        times={a:1.1,b:1.2,c:1.05}
        record(root/'latency.json',dict(run='new-final-run',median_seconds=times,warmup=3,timed=10,
               order=reader.final.masked.timing_order(rows,arms),
               samples={arm:[dict(id=r['id'],seed=r['seed'],seconds=times[arm]) for r in rows[3:13]] for arm in arms}))
        report=dict(n=5000,roles=roles,physical=physical,selection_sha256=plot.digest(select),final_manifest_sha256=plot.digest(manifest),
                    source_route_sha256=plot.digest(root/'source_route.json'),feature_sha256=dict(h,reference='ref'),run='new-final-run',
                    fresh={'feature_sha256':{c:h[c],'reference':'ref'}},scores={a:{'fid':28.},b:{'fid':26.},c:{'fid':25.}},
                    contrasts={'selected_minus_anchor':{'delta':-1.,'approximate_t95':[-2.1,.1]},
                               'selected_minus_baseline':{'delta':-3.,'approximate_t95':[-4.,-2.]}},
                    median_seconds=times,latency_sha256=plot.digest(root/'latency.json'))
        record(root/'confirmation.json',report)
        done=dict(n=5000,status='measured',run=report['run'],selection_sha256=report['selection_sha256'],
                  latency_sha256=report['latency_sha256'],confirmation_sha256=plot.digest(root/'confirmation.json'))
        points,intervals=[],[]
        source=reader.paths_for_final(root,route,assignment,report)
        reader.publish(plot,reader.FINAL,root,root,manifest,select,assignment,report,done,source,points,intervals)
        self.assertEqual({r['timing_source'] for r in points},{'final/latency.json'})
        self.assertEqual({r['feature_path'] for r in points},{plot.rel(f) for f in paths.values()})
        self.assertEqual([r['candidate'] for r in intervals if r['primary']],['selected'])
        plot.render(points,intervals,root)
        draw(points,root,plot.STYLE)
        for name in ('fid_latency','fid_latency_main'):
            self.assertTrue((root/(name+'.png')).is_file())
            self.assertTrue((root/(name+'.pdf')).is_file())

    def test_closed_final_only_publishes_400(self):
        self.archive400()
        record(self.final/'selection.json',dict(advance=False))
        record(self.final/'completion.json',dict(status='not_advanced',n=0))
        points,terms,pending,rejected=[],[],[],[]
        with patch.object(reader.confirm,'execute') as holdout, patch.object(reader.final,'run') as final:
            reader.collect(plot,SimpleNamespace(values={}),points,terms,pending,rejected)
            holdout.assert_called_once_with('verify')
            final.assert_called_once_with('verify')
        self.assertEqual({r['protocol'] for r in points},{reader.HOLDOUT})
        self.assertEqual([r['status'] for r in rejected],['not_advanced'])
        self.assertEqual(pending,[])


if __name__=='__main__':
    main()
