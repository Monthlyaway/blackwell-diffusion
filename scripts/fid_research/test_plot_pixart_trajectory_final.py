"""Exercise report-side FID5000 eligibility, image source reuse and same-round timing on CPU."""
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import pixart_trajectory_final5000 as final
import plot_fid_latency as plot
import plot_pixart_trajectory_final as chart
from plot_deployment_summary import panel_rows
from test_pixart_trajectory_final5000 import BASE, CENTER, MIXED, FULL, ROLES, OLD_CENTER
import test_pixart_trajectory_final5000 as core_test
from test_plot_pixart_masked_kv import save


class TrajectoryFinalReport(unittest.TestCase):
    def test_physical_features_from_fresh_and_borrowed_sessions(self):
        fixture=core_test.FinalTrajectory()
        for reuse in [True,False]:
            with self.subTest(reuse=reuse),ExitStack() as ctx:
                out,old,src,cal,rows,spec,decision,weights=fixture.fixture(ctx)
                if reuse:
                    fixture.make_old(old,src,cal,rows,spec)
                final.measured(spec,rows,decision,weights)
                ex=plot.read(out/'execution.json')
                report=plot.read(out/'confirmation.json')
                x,paths,sessions=chart.feature_inputs(plot,spec,rows,decision,ex,report)
                self.assertEqual(set(x),{'reference',*ROLES.values()})
                self.assertEqual({a:plot.digest(p) for a,p in paths.items()},report['feature_sha256'])
                run=plot.digest(out/'execution.json')
                self.assertEqual(sessions[FULL],run)
                self.assertEqual({k for k,v in sessions.items() if v!=run},{'reference',BASE,CENTER,MIXED} if reuse else set())
                image=(old/'ordinary/images'/OLD_CENTER if reuse else out/'ordinary/images'/BASE)/'0.png'
                image.write_bytes(b'changed generation')
                with self.assertRaisesRegex(ValueError,'image or receipt changed'):
                    chart.feature_inputs(plot,spec,rows,decision,ex,report)

    def test_promotion_clocks_and_results(self):
        with ExitStack() as ctx:
            top=Path(ctx.enter_context(TemporaryDirectory()))
            source_spec=plot.read(final.OUT/'protocol.json')['spec']
            training=plot.read(final.study.OUT/'protocol.json')
            old_protocol=plot.read(final.previous.OUT/'protocol.json')
            parent,old,root=(top/k for k in ('train','old','final'))
            ctx.enter_context(patch.multiple(final,OUT=root,MANIFEST=top/'manifest.json'))
            ctx.enter_context(patch.object(final.previous,'OUT',old))
            ctx.enter_context(patch.object(final.study,'OUT',parent))
            ctx.enter_context(patch.object(plot,'rel',str))
            source={a:'packed'+a for a in (BASE,CENTER,FULL)}
            proto=save(parent/'protocol.json',training)
            fit=save(parent/'fit/completion.json',{})
            impl=save(parent/'implementation.json',{})
            old_time=save(parent/'confirm/latency.json',{})
            frozen=dict(winners={'full':FULL},points={FULL:[.5,.75],BASE:[0.,0.],CENTER:[.5,.5]},
                        aliases={FULL:FULL},physical=source)
            selsha=save(parent/'search/selection.json',frozen)
            oldconf=save(parent/'confirm/completion.json',dict(roles={**ROLES,'terminal':CENTER}))
            q1={FULL:1.5,CENTER:1.4,BASE:2.,MIXED:1.3}
            secs={FULL:1.02,BASE:1.,CENTER:.99,MIXED:1.01}
            development=[dict(model='pixart',protocol=chart.DEVELOPMENT,method=a,fid=q,seconds=secs[a],
                         score_sha256=oldconf,timing_sha256=old_time,parameters_json=json.dumps(dict(packed_sha256=source.get(a))))
                         for a,q in q1.items()]
            rows=[dict(id=f'id{i}',category=str(i%10),seed=i,filename=f'f{i}') for i in range(5000)]
            manifest=save(final.MANIFEST,rows)
            ctx.enter_context(patch.object(final,'final_rows',return_value=rows))
            labels=final.study.groups(rows)
            old_protocol['final_manifest_sha256']=manifest
            prior=save(old/'protocol.json',old_protocol)
            spec=dict(**{k:source_spec[k] for k in ('settings','scorer','grid_selection','sources','archive_sha256','calibration','grid_implementation')},n=5000,roles=final.ROLE_ORDER,pairs=[list(k) for k in final.PAIRS],manifest=manifest,
                      ids=final.study.objhash([r['id'] for r in rows]),labels=final.study.objhash(labels.tolist()),
                      objective_protocol=proto,prior_final_protocol=prior)
            ph=save(root/'protocol.json',dict(spec=spec))
            def seal_gate(advance):
                decision=dict(advance=advance,final_protocol=ph,winner=FULL,gain=frozen['points'][FULL],roles=ROLES,weights_sha256=source,
                    seconds400={k:secs[a] for k,a in ROLES.items()},fid400={k:q1[a] for k,a in ROLES.items()},
                    trajectory_implementation=impl,fit=fit,search=selsha,confirm=oldconf,timing=old_time)
                return save(root/'selection.json',decision)
            points,intervals,pending,rejected=development.copy(),[],[],[]
            metrics=plot.FeatureMetrics(root)
            chart.collect(plot,metrics,points,intervals,pending,rejected)
            self.assertEqual((len(points),len(intervals),len(pending)),(4,0,1))
            end=root/'completion.json'
            save(end,dict(status='not_advanced',n=0,protocol_sha256=ph,selection_sha256=seal_gate(False)))
            chart.collect(plot,metrics,points,intervals,[],rejected)
            self.assertEqual((len(points),len(intervals),rejected[0]['status']),(4,0,'not_advanced'))
            self.assertAlmostEqual(rejected[0]['delta_vs_center'],.1)
            save(end,dict(status='measured',n=5000,protocol_sha256=ph,selection_sha256=seal_gate(True)))
            with self.assertRaisesRegex(ValueError,'eligibility'):
                chart.collect(plot,metrics,points,intervals,[],[])
            q1[FULL]=1.25
            development[0]['fid']=q1[FULL]
            sel=seal_gate(True)
            mode=save(root/'reuse.json',dict(mode='verified_grid5000'))
            arms=list(ROLES.values())
            run=save(root/'execution.json',dict(final_protocol=ph,selection_sha256=sel,physical=source,reuse=mode,
                roles=ROLES,arms=arms,new_arms=[FULL],gpu='RTX 5090',ordinary_deployment=True))
            # The old FID400 and final timing records intentionally have different medians.
            sf={a:1.3+j*.02 for j,a in enumerate(arms)}
            clock=root/'latency.json'
            timing=dict(run=run,warmup=3,timed=10,median_seconds=sf,order=final.grid.timing_order(rows,arms),
                        samples={a:[dict(id=r['id'],seed=r['seed'],seconds=s) for r in rows[3:13]] for a,s in sf.items()})
            th=save(clock,timing)
            x=np.random.default_rng(17).normal(size=(5000,3))
            banks={a:x+j+.25 for j,a in enumerate(arms)}
            estimates=final.estimates(banks,x,labels,ROLES)
            paths={a:(old if a!=FULL else root)/'ordinary/features'/(a+'.npz') for a in [*arms,'reference']}
            sources={a:'previous' if a!=FULL else run for a in paths}
            ctx.enter_context(patch.object(chart,'feature_inputs',side_effect=lambda *args:({**banks,'reference':x},paths,sources)))
            score=dict(n=5000,run=run,selection_sha256=sel,latency_sha256=th,roles=ROLES,median_seconds=sf,
                       feature_sha256={k:'feature-'+k for k in paths},**estimates)
            def finish():
                sh=save(root/'confirmation.json',score)
                save(end,dict(status='measured',n=5000,run=run,protocol_sha256=ph,selection_sha256=sel,latency_sha256=th,confirmation_sha256=sh))
            finish()
            chart.collect(plot,metrics,points,intervals,[],[])
            new=[p for p in points if p['protocol']==chart.PANEL]
            self.assertEqual(len(new),4)
            self.assertEqual(panel_rows(new+[dict(new[0],protocol='pixart_masked_kv5000')],'pixart'),new)
            self.assertEqual(len(intervals),5)
            self.assertEqual({p['timing_sha256'] for p in new},{th})
            self.assertEqual({p['method']:p['seconds'] for p in new},sf)
            self.assertEqual({p['method'] for p in new if json.loads(p['parameters_json'])['borrowed_control']},{BASE,CENTER,MIXED})
            score['median_seconds']=secs
            finish()
            with self.assertRaisesRegex(ValueError,'timing'):
                chart.collect(plot,metrics,development.copy(),[],[],[])


if __name__=='__main__':
    unittest.main()
