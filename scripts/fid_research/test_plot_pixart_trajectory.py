"""Exercise full-trajectory FID400 roles, ordinary timings, and physical feature provenance."""
from pathlib import Path
import json
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import plot_fid_latency as plot
from plot_deployment_summary import draw, panel_rows
import plot_pixart_trajectory as chart
from test_plot_pixart_masked_kv import flat_fid, save

study = chart.study


class TrajectoryReport(unittest.TestCase):
    def test_pending(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            save(root/'protocol.json',plot.read(study.OUT/'protocol.json'))
            with patch.object(study,'OUT',root),patch.object(plot,'rel',str):
                points,intervals,pending=[],[],[]
                chart.collect(plot,None,points,intervals,pending)
                self.assertEqual((points,intervals,len(pending)),([],[],1))
                self.assertEqual((pending[0]['fit_count'],pending[0]['search_count'],pending[0]['confirm_count']),(40,100,400))

    def test_fit_trace_and_points(self):
        rows=[dict(id=f'x{i}',filename=f'x{i}',seed=i) for i in range(40)]
        spec=dict(center=[.5,.5],calibration='cfg')
        steps=np.tile([1.,2.],(20,1))
        with TemporaryDirectory() as temp,patch.object(study,'OUT',Path(temp)):
            root=Path(temp)
            pilot=save(root/'pilot/execution.json',dict(rows=['x0'],impl='impl',gains=spec['center']))
            save(root/'pilot/completion.json',dict(n=1,fid=None,repeated_pixels_exact=True,repeated_final_latent_exact=True,run=pilot))
            run=save(root/'fit/execution.json',dict(mode='fit',impl='impl',rows=[r['id'] for r in rows],gains=spec['center'],device='RTX 5090'))
            signatures=[]
            for r in rows:
                f=r['filename']
                trace=save(root/'fit/captures'/(f+'.pt'),f+' trace')
                png=save(root/'fit/images'/(f+'.png'),f+' RGB')
                receipt=dict(id=r['id'],run=run,trace=trace,png=png,seed=r['seed'])
                save(root/'fit/rows'/(f+'.json'),receipt)
                signatures.append(save(root/'fit/gradients'/(f+'.json'),dict(**receipt,image_audit=dict(exact_rgb=True),
                    trajectory_audit=dict(per_step_gains=steps.tolist()),full=steps.sum(0).tolist(),terminal=steps[-1].tolist())))
            full=(len(rows)*steps.sum(0)).tolist()
            terminal=(len(rows)*steps[-1]).tolist()
            points=study.proposals(spec['center'],dict(full=full,terminal=terminal))
            receipt=dict(run=run,n=40,fid=211.,full_gradient=full,terminal_gradient=terminal,per_row_receipts=study.objhash(signatures),
                points=points,deterministic_down=dict(layers=280),physical_vjp=dict(layer_count=280,kv_count=56,kv_calibration_sha256='cfg'))
            path=root/'fit/completion.json'
            save(path,receipt)
            with patch.object(study,'packed_weights',return_value=(None,{},{})):
                self.assertEqual(chart.check_fit(plot,spec,rows,'impl')[0],points)
                receipt['points']['full_0']=[0.,0.]
                save(path,receipt)
                with self.assertRaisesRegex(ValueError,'proposals'):
                    chart.check_fit(plot,spec,rows,'impl')

    def test_ordinary_and_corruption(self):
        # Same full and terminal physical point, or both alias the existing center.
        for center in (False,True):
            with self.subTest(center=center),TemporaryDirectory() as temp:
                self.exercise(Path(temp),center)

    def exercise(self,root,center):
        actual=study.OUT
        spec=plot.read(actual/'protocol.json')['spec']
        sample=root/'pixel'
        sample.write_bytes(b'fixture PNG bytes')
        image_sha=plot.digest(sample)
        panels={}
        for role,n in [('fit',40),('search',100),('confirm',400)]:
            rows=[dict(id=f'{role}{i}',category=str(i%10),seed=i,filename=f'{role}{i}',reference_image=str(sample)) for i in range(n)]
            panels[role]=rows
            spec['panels'][role]=dict(n=n,manifest=save(root/(role+'.json'),rows),images=study.objhash([image_sha]*n))
        impl=plot.read(actual/'implementation.json')
        impl['protocol']=save(root/'protocol.json',dict(spec=spec))
        impl_sha=save(root/'implementation.json',impl)
        fit_sha=save(root/'fit/completion.json',dict(fixture=True))
        base,origin,mixed=chart.BASE,chart.CENTER,chart.MIXED
        params=study.proposals(spec['center'],dict(full=[-1.,0.],terminal=[-1.,0.]))
        roles={k:k.replace('terminal_','full_') for k in params}
        hashes={k:'packed_'+v for k,v in roles.items()}
        def publish(stage,arm_roles,offsets,selection):
            folder=root/stage
            rows=panels[stage]
            arms=list(dict.fromkeys(arm_roles.values()))
            run=save(folder/'execution.json',dict(impl=impl_sha,fit=fit_sha,physical=hashes,roles=arm_roles,selection=selection,
                manifest=spec['panels'][stage]['manifest'],device='RTX 5090',deterministic_reduction=stage=='search'))
            schedule=study.grid.orders(rows,arms,'masked-kv/'+stage)
            for a in arms:
                (folder/'images'/a).mkdir(parents=True)
            receipts=[]
            for r in rows:
                for a in arms:
                    os.link(sample,folder/'images'/a/(r['filename']+'.png'))
                receipts.append(save(folder/'rows'/(r['filename']+'.json'),dict(id=r['id'],seed=r['seed'],run=run,
                              order=schedule[r['id']],images=dict.fromkeys(arms,image_sha))))
            receipt=study.objhash(receipts)
            sources,scores={},{}
            for a in ['reference',*arms]:
                path=folder/'features'/(a+'.npz')
                path.parent.mkdir(exist_ok=True)
                x=np.zeros((len(rows),2048),np.float32)
                x[:,0]=offsets.get(a,0)
                meta=dict(spec['scorer'],source=a,run=run,image_hashes=[image_sha]*len(rows),ordered_receipts_sha256=receipt)
                np.savez_compressed(path,features=x,ids=[r['id'] for r in rows],provenance=json.dumps(meta))
                sources[a]=plot.digest(path)
                if a!='reference':
                    scores[a]={'fid':float(x[0,0]**2)}
            return dict(run=run,n=len(rows),ordered_receipts_sha256=receipt,feature_sha256=sources,order_sha256=study.objhash(schedule),scores=scores)
        best=origin if center else 'full_0'
        report=publish('search',roles,{base:.25,origin:1 if center else 3,'full_0':2,'full_1':4},None)
        winners=study.choose(params,roles,report['scores'])
        selected=save(root/'search/selection.json',dict(**report,fit=fit_sha,aliases=roles,physical=hashes,points=params,winners=winners))
        confirm_roles={base:base,origin:origin,'full':best,'terminal':best,mixed:mixed}
        arms=list(dict.fromkeys(confirm_roles.values()))
        final=publish('confirm',confirm_roles,{a:j+3 for j,a in enumerate(arms)},selected)
        cohort=panels['confirm']
        times={a:1.+.25*j for j,a in enumerate(arms)}
        timing=dict(run=final['run'],order=study.grid.timing_order(cohort,arms),warmup=3,timed=10,median_seconds=times,
                    samples={a:[dict(id=r['id'],seed=r['seed'],seconds=v) for r in cohort[3:13]] for a,v in times.items()})
        clock=root/'confirm/latency.json'
        th=save(clock,timing)
        contrasts={}
        for k in chart.CONTROLS:
            v=final['scores'][best]['fid']-final['scores'][confirm_roles[k]]['fid']
            contrasts['full_minus_'+k]=dict(full=dict(delta=dict(fid=v)),leave_group_out=[dict(delta=dict(fid=v))]*10,
                                           intervals=dict(fid=dict(delete_group_se=0.,approximate_t95=[v,v])))
        end=root/'confirm/completion.json'
        final.update(roles=confirm_roles,points=params,seconds=times,contrasts=contrasts,latency=th,selection=selected,status='measured')
        save(end,final)
        with patch.object(study,'OUT',root),patch.object(study,'load',return_value=(spec,panels)),patch.object(plot,'rel',str), \
                patch.object(chart,'check_fit',return_value=(params,roles,hashes)),patch.object(study.grid,'fid_terms',flat_fid), \
                patch.object(plot,'fid_terms',flat_fid):
            points,intervals,pending=[],[],[]
            metrics=plot.FeatureMetrics(root)
            chart.collect(plot,metrics,points,intervals,pending)
            self.assertEqual((len(points),len(intervals),len(pending)),(len(arms),4,0))
            self.assertEqual({r['count'] for r in points},{400})
            self.assertEqual({r['timing_sha256'] for r in points},{th})
            self.assertEqual({r['native_projection_count'] for r in points},{224,280})
            self.assertEqual([r['contrast'] for r in intervals if r['primary']],['full_minus_'+origin])
            self.assertEqual(next(r['difference'] for r in intervals if r['contrast']=='full_minus_terminal'),0.)
            self.assertTrue(any('Full' in r['label'] and 'Terminal' in r['label'] for r in points))
            dummy=dict(points[0],protocol='pixart_masked_kv800',count=800)
            self.assertEqual(panel_rows([dummy,*points],'pixart'),points)
            if center:
                plot.render(points,intervals,root)
                draw(points,root,plot.STYLE)
                self.assertGreater((root/'fid_latency_main.png').stat().st_size,1000)
            ex=root/'confirm/execution.json'
            original=plot.read(ex)
            save(ex,dict(original,deterministic_reduction=True))
            with self.assertRaisesRegex(ValueError,'reduction'):
                chart.collect(plot,metrics,[],[],[])
            save(ex,original)
            final['seconds']=dict(times,**{best:10.})
            save(end,final)
            with self.assertRaisesRegex(ValueError,'deployment'):
                chart.collect(plot,metrics,[],[],[])
            final['seconds']=times
            save(end,final)
            img=root/'confirm/images'/best/(cohort[0]['filename']+'.png')
            img.unlink()
            img.write_bytes(b'a different physical output')
            with self.assertRaisesRegex(ValueError,'image or receipt changed'):
                chart.collect(plot,metrics,[],[],[])


if __name__=='__main__':
    unittest.main()
