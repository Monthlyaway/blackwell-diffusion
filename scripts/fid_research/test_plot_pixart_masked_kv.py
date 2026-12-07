"""Exercise FID800 display priority, native weight aliases, physical timing and score provenance."""
from pathlib import Path
import json
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import pixart_kv_fid_search as study
import plot_pixart_masked_kv as chart
import plot_fid_latency as plot
from plot_deployment_summary import draw, panel_rows


def save(path, data):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(data))
    return plot.digest(path)


def flat_fid(x,y):
    # Every row of each synthetic population is equal, so the covariance term is zero.
    return {'fid':float((x[0,0]-y[0,0])**2)}


class TestMaskedKV(unittest.TestCase):
    def test_registered_pending(self):
        registered=study.OUT
        with TemporaryDirectory() as d:
            root=Path(d)
            for name in ('protocol.json','search200.json','confirm800.json'):
                (root/name).symlink_to(registered/name)
            with patch.object(study,'OUT',root),patch.object(plot,'rel',lambda path:path.name):
                pending=[]
                chart.collect(plot,None,[],[],pending)
                self.assertEqual((pending[0]['search_count'],pending[0]['confirm_count']),(200,800))
                self.assertEqual(pending[0]['protocol_sha256'],plot.digest(registered/'protocol.json'))

    def test_ordinary_selection_and_corruption(self):
        for alias in (False,True):
            with self.subTest(zero=alias),TemporaryDirectory() as d:
                root=Path(d)/'masked_kv_fid_v1'
                root.mkdir()
                with patch.object(study,'OUT',root),patch.object(plot,'rel',lambda p:str(Path(p).relative_to(root))), \
                        patch.object(plot,'fid_terms',flat_fid):
                    self.exercise(root,alias)

    def exercise(self,root,alias):
        base,mixed=study.BASE,study.MIXED
        sample=root/'rgb'
        sample.write_bytes(b'fixture physical image bytes')
        image_hash=plot.digest(sample)
        rows=[dict(id=f'r{i}',category=str(i%10),seed=i,filename=f'r{i}',reference_image=str(sample)) for i in range(1000)]
        query,cohort=rows[:200],rows[200:]
        aliases={a:a for a in study.POINTS}
        if alias:
            aliases['keys']=base
        physical={a:'hash_'+a for a in dict.fromkeys(aliases.values())}
        winner=base if alias else 'keys'
        native_arms=list(physical)
        roles={base:base,'fid':winner,mixed:mixed}
        arms=list(dict.fromkeys(roles.values()))
        plan=dict(candidates=[list(v) for v in study.POINTS.values()],source_config_sha256='source',archive_sha256='archive',
                  settings=dict(steps=20,batch=1,guidance=4.5,resolution=1024,generation_matmul_tf32=False,generation_cudnn_tf32=True),
                  scorer=dict(mode='clean'))
        for stage,panel in [('search',query),('confirm',cohort)]:
            plan[stage+'_manifest_sha256']=save(root/f'{stage}{len(panel)}.json',panel)
            plan[stage+'_reference_ordered_sha256']=study.objhash([image_hash]*len(panel))
        proto=save(root/'protocol.json',plan)
        impl=save(root/'implementation.json',dict(protocol_sha256=proto))
        def publish(stage,panel,physical_arms,offsets,**extra):
            folder=root/stage
            ex=dict(stage=stage,protocol_sha256=proto,implementation_sha256=impl,native_config_sha256='source',archive_sha256='archive',
                    fit_sha256='fit',aliases=aliases,packed_weights=physical,gpu='5090',matmul_tf32=False,cudnn_tf32=True,
                    arms=physical_arms,manifest_sha256=plan[stage+'_manifest_sha256'],reference_sha256=plan[stage+'_reference_ordered_sha256'],**extra)
            run=save(folder/'execution.json',ex)
            order=study.orders(panel,physical_arms,'masked-kv/'+stage)
            for a in physical_arms:
                (folder/'images'/a).mkdir(parents=True)
            receipts=[]
            for r in panel:
                for a in physical_arms:
                    os.link(sample,folder/'images'/a/(r['filename']+'.png'))
                receipts.append(save(folder/'rows'/(r['filename']+'.json'),dict(id=r['id'],seed=r['seed'],run=run,
                    order=order[r['id']],images=dict.fromkeys(physical_arms,image_hash))))
            receipts=study.objhash(receipts)
            scores,banks={},{}
            for a in ['reference',*physical_arms]:
                f=folder/'features'/(a+'.npz')
                f.parent.mkdir(exist_ok=True)
                x=np.zeros((len(panel),2048),dtype=np.float32)
                offset=offsets.get(a,0)
                x[:,0]=offset
                provenance=dict(plan['scorer'],run=run,source=a,ordered_receipts_sha256=receipts,image_hashes=[image_hash]*len(panel))
                np.savez_compressed(f, features=x, ids=[r['id'] for r in panel],provenance=json.dumps(provenance))
                banks[a]=plot.digest(f)
                if a!='reference':
                    scores[a]={'fid':float(offset**2)}
            return dict(run=run,n=len(panel),ordered_receipts_sha256=receipts,feature_sha256=banks,order_sha256=study.objhash(order),scores=scores)
        search=publish('search',query,native_arms,{a:1 if a==winner else 3 for a in native_arms})
        sel=save(root/'selection.json',study.choice(search,aliases,physical))
        report=publish('confirm',cohort,arms,{a:j+2 for j,a in enumerate(arms)},selection_sha256=sel)
        run=report['run']
        seconds={a:float(j+1) for j,a in enumerate(arms)}
        timing=save(root/'latency.json',dict(run=run,warmup=3,timed=10,order=study.timing_order(cohort,arms),median_seconds=seconds,
                    samples={a:[dict(id=r['id'],seed=r['seed'],seconds=v) for r in cohort[3:13]] for a,v in seconds.items()}))
        contrast={}
        for a,b in chart.PAIRS:
            delta=report['scores'][roles[a]]['fid']-report['scores'][roles[b]]['fid']
            contrast[a+'_minus_'+b]=dict(full=dict(delta=dict(fid=delta)),leave_group_out=[dict(delta=dict(fid=delta))]*10,
                                         intervals=dict(fid=dict(delete_group_se=0,approximate_t95=[delta,delta])))
        report.update(contrasts=contrast,roles=roles,selection_sha256=sel,latency_sha256=timing,median_seconds=seconds,
                      delete_labels_sha256=study.objhash(study.groups(cohort).tolist()))
        score=save(root/'confirmation.json',report)
        save(root/'completion.json',dict(status='measured',n=800,run=run,new_confirmation_images=800*len(arms),unique_arms=len(arms),
             confirmation_sha256=score,latency_sha256=timing,selection_sha256=sel))
        metrics=plot.FeatureMetrics(root)
        points,intervals,pending=[],[],[]
        with patch.object(chart,'calibrated',return_value=(aliases,physical)):
            chart.collect(plot,metrics,points,intervals,pending)
            self.assertEqual((len(points),len(intervals),len(pending)),(len(arms),3,0))
            self.assertEqual({p['timing_sha256'] for p in points},{timing})
            self.assertEqual({p['native_projection_count'] for p in points},{224,280})
            self.assertEqual(sum(c['primary'] for c in intervals),1)
            if alias:
                self.assertEqual(next(p['label'] for p in points if p['method']==base),'SVD32 = FID pick')
                self.assertEqual(next(c['difference'] for c in intervals if c['primary']),0)
            old=dict(points[0],protocol='pixart_scope_baselines400',count=400)
            self.assertEqual(panel_rows([old],'pixart'),[old])
            self.assertEqual(panel_rows([old,*points],'pixart'),points)
            plot.render(points,intervals,root)
            draw([old,*points],root,plot.STYLE)
            self.assertTrue((root/'fid_latency_main.png').stat().st_size>1000)
            self.assertTrue((root/'fid_latency.png').stat().st_size>1000)
            p=root/'confirm/images'/base/'r200.png'
            p.unlink()
            p.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'image or receipt changed'):
                chart.collect(plot,metrics,[],[],[])


if __name__=='__main__':
    unittest.main()
