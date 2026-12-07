"""Exercise the promotion receipt and every final SANA plot branch without GPU inference."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import plot_fid_latency as plot
import plot_sana_final
import sana_final5000 as run
from test_plot_sana_radius import bank, checksum, ZeroRealMetrics


def adapt(rows, intervals, pending, rejected):
    plot_sana_final.collect(plot, ZeroRealMetrics(), rows, intervals, pending, rejected)


class PlotSanaFinal(unittest.TestCase):
    def test_pending_nonadvance_and_measured(self):
        with tempfile.TemporaryDirectory() as name:
            base = Path(name)
            with patch.multiple(plot,ROOT=base,RESULTS=base/'results'):
                root = plot.RESULTS/'sana/frozen_supervisor_final5000_v1'
                out, intervals, pending, rejected = [], [], [], []
                adapt(out, intervals, pending, rejected)
                self.assertEqual(len(pending), 1)
                panel = [dict(id=str(i),seed=i,filename=str(i)) for i in range(5000)]
                timed = panel[:400]
                protocol = plot.RESULTS/'fid_protocol'
                run.save(protocol/'final5000.json',panel)
                run.save(protocol/'search400.json',timed)
                registry = dict(steps=20,n=5000,batch=1,resolution=1024,groups=10,seed=run.SEED,role_order=run.ORDER,
                    controls=run.CONTROLS,max_latency_ratio=1.05,panel_sha256=plot.digest(protocol/'final5000.json'),
                    ordered_rows_sha256=checksum(panel),timing_manifest_sha256=plot.digest(protocol/'search400.json'),
                    feature_policy=dict(mode='clean'))
                run.save(root/'protocol.json',dict(design=registry))
                protocol_sha = plot.digest(root/'protocol.json')
                measurements = {role:dict(gains=[.9375,1.],seconds=.91,svd_seconds=.90,fid=102.,svd_fid=101.,i3_fid=100.)
                                for role in run.ORDER}
                def lock():
                    ranking,winner=run.choose(measurements,run.ORDER,1.05)
                    decision=dict(holdout_inputs={},protocol_sha256=protocol_sha,estimates=measurements,physical_ranking=ranking,
                        selected_role=winner['role'] if winner else None,gains=winner['gains'] if winner else None)
                    run.save(root/'selection.json',decision)
                    return plot.digest(root/'selection.json')
                sel_sha=lock()
                run.save(root/'completion.json',dict(status='not_advanced',n=0,selected_role=None,
                    protocol_sha256=protocol_sha,selection_sha256=sel_sha))
                adapt(out,intervals,[],rejected)
                self.assertEqual((len(rejected),len(out)),(1,0))
                for row in measurements.values():
                    row['fid']=99.
                sel_sha=lock()
                role=run.ORDER[0]
                gains=measurements[role]['gains']
                configs={key:dict(source='svd' if key=='selected' else key,gains=gains if key=='selected' else list(run.BASE))
                         for key in [*run.CONTROLS,'selected']}
                real_hashes = ['test']*5000
                run.save(root/'design.json',dict(selection_sha256=sel_sha,manifest_sha256=registry['panel_sha256'],features=registry['feature_policy'],
                    configurations=configs,reference_hashes_sha256=checksum(real_hashes)))
                design_sha=plot.digest(root/'design.json')
                ids=[r['id'] for r in panel]
                policy=registry['feature_policy']
                rb=bank(root/'svd/reference/final5000/real.npz',ids,0,dict(policy,source='real MJHQ',image_hashes=real_hashes))
                scores={}
                times={}
                for i,(key,cfg) in enumerate(configs.items(),1):
                    tag=run.tag(cfg['gains'])
                    src=cfg['source']
                    loc=root/src/'final5000'/tag
                    run.save(root/src/'source.json',dict(source=src))
                    sha=bank(loc/'features.npz',ids,i,dict(policy,source=plot.digest(root/src/'source.json'),gains=cfg['gains']))
                    scores[key]=dict(count=5000,fid=float(i*i),features_sha256=sha,gains=cfg['gains'])
                    run.save(loc/'fid.json',scores[key])
                    run.save(loc/'manifest.json',panel)
                    run.save(loc/'gains.json',cfg['gains'])
                    run.save(loc/'deployment.json',dict(**cfg,count=5000,design_sha256=design_sha,selection_sha256=sel_sha,
                        down_backend='bf16' if src=='bf16' else 'native'))
                    times[key]=dict(median_seconds=float(i),samples=[dict(**r,seconds=float(i)) for r in timed[3:13]])
                    path=root/'timings'/(src+'.json')
                    timing=run.read(path) if path.exists() else dict(warmup=3,repeats=10,design_sha256=design_sha,measurements={})
                    timing['measurements'][tag]=times[key]
                    run.save(path,timing)
                pairs={}
                for key in run.CONTROLS:
                    delta=scores['selected']['fid']-scores[key]['fid']
                    stats=dict(count=5000,seed=run.SEED,groups=10,full=dict(difference=delta),leave_group_out_delta=[delta]*10,
                               delete_group_se=0.,approximate_t95=[delta,delta])
                    run.save(root/'contrasts'/('selected_minus_'+key+'.json'),dict(design_sha256=design_sha,stats=stats,
                        features=[scores['selected']['features_sha256'],scores[key]['features_sha256'],rb]))
                    pairs[key]=stats
                run.save(root/'confirmation.json',dict(n=5000,primary_control='i3',selected_role=role,gains=gains,reference_sha256=rb,
                    scores=scores,paired_selected_minus=pairs,design_sha256=design_sha,selection_sha256=sel_sha))
                run.save(root/'latency.json',dict(design_sha256=design_sha,selection_sha256=sel_sha,measurements=times,
                    selected_over_control={k:times['selected']['median_seconds']/times[k]['median_seconds'] for k in run.CONTROLS}))
                run.save(root/'completion.json',dict(status='measured',n=5000,selected_role=role,protocol_sha256=protocol_sha,selection_sha256=sel_sha,
                    confirmation_sha256=plot.digest(root/'confirmation.json'),latency_sha256=plot.digest(root/'latency.json')))
                adapt(out,intervals,[],[])
                self.assertEqual(len(out),4)
                self.assertEqual(len(intervals),3)
                self.assertEqual(intervals[0]['baseline'],'local')
                self.assertTrue(all(r['protocol']=='fresh_final5000' for r in out))
                plot.render(out,intervals,base)
                self.assertTrue((base/'fid_latency.png').is_file())
                wrong=run.read(root/'confirmation.json')
                wrong['primary_control']='bf16'
                run.save(root/'confirmation.json',wrong)
                with self.assertRaises(ValueError):
                    adapt([],[],[],[])


if __name__=='__main__':
    unittest.main()
