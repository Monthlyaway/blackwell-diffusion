"""CPU fixtures for ordinary FID400 and the two gated PixArt FID5000 plots."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import pixart_pooled_coordinate as fit
import pixart_pooled_coordinate_confirm as ordinary
import pixart_pooled_coordinate_final5000 as final
import pixart_reference_final5000 as reference
import plot_fid_latency as plot
from plot_deployment_summary import panel_rows
import plot_pixart_coordinate_results as chart
from test_plot_pixart_masked_kv import save


class CoordinatePlotTests(unittest.TestCase):
    def setUp(self):
        self.ctx=ExitStack()
        self.addCleanup(self.ctx.close)
        self.root=Path(self.ctx.enter_context(TemporaryDirectory(dir=plot.ROOT)))
        for module,folder in ((fit,'coordinate'),(ordinary,'coordinate'),(final,'coordinate/final5000'),
                              (reference,'choice/final5000'),(reference.choice,'choice')):
            self.ctx.enter_context(patch.object(module,'OUT',self.root/folder))
        self.points,self.intervals,self.pending,self.rejected=[],[],[],[]
        self.metrics=plot.FeatureMetrics(self.root)

    def collect(self):
        self.pending.clear()
        return chart.collect(plot,self.metrics,self.points,self.intervals,self.pending,self.rejected)

    def test_three_absent_panels_only_register_pending(self):
        self.collect()
        self.assertEqual(len(self.pending),3)
        self.assertTrue(all(p['model']=='pixart' and p['missing'] for p in self.pending))
        self.assertFalse(self.points or self.intervals or self.rejected)
        self.assertFalse(list(self.root.rglob('completion.json')))

    def rows_and_clock(self, n, physical):
        rows=[dict(id="fixture:"+str(i),filename=str(i),seed=i,category=str(i%10)) for i in range(n)]
        representatives={}
        timed={role:representatives.setdefault(h,role) for role,h in physical.items()}
        arms=list(representatives.values())
        medians={a:1.+i*.125 for i,a in enumerate(arms)}
        samples={a:[dict(id=r["id"],seed=r["seed"],seconds=m) for r in rows[3:13]]
                 for a,m in medians.items()}
        clock=self.root/"clock.json"
        raw=dict(run="run",order=ordinary.grid.timing_order(rows,arms),warmup=3,timed=10,
                 samples=samples,median_seconds=medians)
        timing=dict(path=plot.rel(clock),sha256=save(clock,raw),arm=timed,session="run",
                    seconds={a:medians[r] for a,r in timed.items()},scope="fixture",reused=False)
        return rows,timing

    def test_closed_coordinate_is_an_alias_without_independent_quality_or_latency(self):
        marker=fit.OUT/'fit.json'
        design=save(fit.OUT/'design.json',{"fixture":"frozen"})
        trained=dict(advance=False,winner=fit.ANCHOR,gains=[.5,.375],selected_physical="anchor",
                     anchor_physical="anchor",fid=157.6,n=140,real_n=2500,new_images=280,scores={})
        sha=save(marker,trained)
        end=ordinary.OUT/'confirm/completion.json'
        save(end,dict(status="not_advanced",stage="confirm",n=0,new_images=0,fit=sha,design=design,
                      manifest="matched400",gains=trained["gains"],selected_physical="anchor",
                      reason="original FID140 anchor retained",physical_alias=ordinary.ANCHOR))
        rows,_=self.rows_and_clock(400,{ordinary.ANCHOR:"anchor"})
        spec={"panels":{"confirm":{"manifest":"matched400"}}}
        self.ctx.enter_context(patch.object(fit,"verify_fit",return_value=trained))
        self.ctx.enter_context(patch.object(ordinary.parent,"load",return_value=(spec,{"confirm":rows})))
        self.ctx.enter_context(patch.object(ordinary,"confirm"))
        self.collect()
        self.assertFalse(self.points or self.intervals)
        self.assertTrue(self.rejected)

    def test_both_closed_final_gates_publish_no_quality_or_latency(self):
        expected={chart.COORD_FINAL,chart.REF_FINAL}
        for module in (final,reference):
            selection=module.OUT/'selection.json'
            decision=dict(advance=False,status='not_advanced')
            sha=save(selection,decision)
            save(module.OUT/'completion.json',dict(selection=sha,status='not_advanced',n=0,new_images=0))
            self.ctx.enter_context(patch.object(module,'register',return_value='impl'))
            self.ctx.enter_context(patch.object(module,'select',return_value=decision))
            self.ctx.enter_context(patch.object(module,'evaluate',side_effect=AssertionError('closed final evaluated')))
        audit=self.collect()
        self.assertEqual({k for k,v in audit.items() if v['status']=='not_advanced'},expected)
        self.assertEqual({v['study'] for v in self.rejected},expected)
        self.assertEqual([v['study'] for v in self.pending],[chart.ORDINARY])
        self.assertFalse(self.points or self.intervals)

    def test_measured_ordinary_rows_and_source_guards(self):
        candidate=ordinary.CANDIDATE
        arms=[candidate,*final.CONTROLS]
        physical={k:'hash-'+k for k in arms}
        rows,timing=self.rows_and_clock(400,physical)
        trained=dict(advance=True)
        sel=fit.OUT/'fit.json'
        sh=save(sel,trained)
        sources={}
        for k in arms:
            f=self.root/(k+'.npz')
            f.write_bytes(k.encode())
            sources[k]=dict(features=plot.rel(f),feature_sha256=plot.digest(f),physical=physical[k])
        scores={k:dict(fid=float(100+i)) for i,k in enumerate(arms)}
        contrasts={}
        for k in arms[1:]:
            delta=scores[candidate]['fid']-scores[k]['fid']
            contrasts[k]=dict(full=dict(delta=dict(fid=delta)),
                              intervals=dict(fid=dict(approximate_t95=[delta-.1,delta+.1])))
        done=ordinary.OUT/'confirm/completion.json'
        end=dict(fit=sh,status="measured",n=400,real_n=400,manifest="m",physical=physical,sources=sources,
                 scores=scores,reference_sha256="ref-hash",timing=timing,contrasts=contrasts,new_images=400)
        save(done,end)
        replay=self.ctx.enter_context(patch.object(ordinary,"confirm"))
        self.ctx.enter_context(patch.object(ordinary.parent,"load",return_value=(
            dict(panels=dict(confirm=dict(manifest="m"))),dict(confirm=rows))))
        self.ctx.enter_context(patch.object(fit,"verify_fit",return_value=trained))
        audit=self.collect()
        replay.assert_called_once()
        self.assertEqual(audit[chart.ORDINARY]["status"],"measured")
        self.assertEqual(len(self.points),len(arms))
        self.assertEqual(len(self.intervals),len(arms)-1)
        primary,=[v for v in self.intervals if v["primary"]]
        self.assertEqual((primary["candidate"],primary["baseline"]),(candidate,ordinary.ANCHOR))
        self.assertTrue(all((r["count"],r["calls"],r["quality_manifest_sha256"])==(400,10,"m")
                            and r["timing_sha256"]==timing["sha256"] and r["selection_sha256"]==sh for r in self.points))
        clock=self.root/'clock.json'
        raw=plot.read(clock)
        original=clock.read_bytes()
        raw['samples'][timing['arm'][candidate]][0]['seed']+=1
        end['timing']=dict(timing,sha256=save(clock,raw))
        save(done,end)
        with self.assertRaisesRegex(ValueError,'Unmatched paired timing prompts, seeds or median'):
            self.collect()
        clock.write_bytes(original)
        end['timing']=timing
        save(done,end)
        (self.root/(candidate+'.npz')).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'scored archive'):
            self.collect()

    def terminal_fixture(self,module,ordered,protocol,alias=False):
        candidate,primary,*other=ordered
        physical={k:k for k in ordered}
        if alias:
            physical[primary]=physical[other[0]]
        rows,timing=self.rows_and_clock(5000,physical)
        directory=module.OUT
        sel=directory/'selection.json'
        d=dict(advance=True)
        selected=save(sel,d)
        run=save(directory/'execution.json',{})
        labels=fit.line.objhash(ordinary.groups(rows).tolist())
        names=list(dict.fromkeys(physical.values()))
        score={a:dict(fid=float((i+1)**2),mean_squared_distance=float((i+1)**2),covariance_distance=0.)
               for i,a in enumerate(names)}
        def bank(arm):
            path=directory/(arm+'.npz')
            path.write_bytes(arm.encode())
            return dict(path=plot.rel(path),archive=plot.digest(path),generation=run)
        sources={a:bank(b) for a,b in physical.items()}
        scores={k:score[v] for k,v in physical.items()}
        base=bank("reference")
        ctrls={k:dict(reference.line.contrast([scores[candidate]]*11,[scores[k]]*11),
                      candidate=candidate,control=k,primary=k==primary) for k in ordered[1:]}
        report=dict(n=5000,new_images=5000,manifest="manifest",labels=labels,physical=physical,selection=selected,
                    sources=sources,timing=timing,reference=base,scores=scores,
                    deleted_scores=[scores]*10,contrasts=ctrls,run=run)
        path=directory/'confirmation.json'
        report_sha=save(path,report)
        done=directory/'completion.json'
        save(done,dict(n=5000,status='measured',new_images=5000,selection=selected,timing=timing['sha256'],
                       confirmation=report_sha,run=run))
        spec=dict(scorer=dict(mode='clean'),final_manifest_sha256="manifest",labels_sha256=labels)
        self.ctx.enter_context(patch.object(module,"register",return_value="impl"))
        self.ctx.enter_context(patch.object(module,"select",return_value=d))
        self.ctx.enter_context(patch.object(module,"evaluate"))
        self.ctx.enter_context(patch.object(reference.peer,"register",return_value=(spec,None,None,rows)))
        def load_bank(path,rows,sha,scorer):
            self.assertEqual(plot.digest(path),sha)
            arm=path.stem
            values=np.zeros((1,2048),np.float32)
            if arm in names:
                values[0,0]=names.index(arm)+1
            return np.broadcast_to(values,(len(rows),2048)),{}
        def score_banks(banks,reference,ix):
            # Constant synthetic feature vectors have exactly zero covariance at every deletion.
            return {k:dict(fid=float(x[0,0]**2),mean_squared_distance=float(x[0,0]**2),covariance_distance=0.)
                    for k,x in banks.items()}
        self.ctx.enter_context(patch.object(reference,"read_feature",side_effect=load_bank))
        compute=self.ctx.enter_context(patch.object(reference.peer.previous,"gaussian_scores",side_effect=score_banks))
        audit=self.collect()
        self.assertEqual(compute.call_count,11)
        self.assertEqual(audit[protocol]['status'],'measured')
        self.assertEqual(len(self.points),len(names))
        self.assertEqual(len(self.intervals),len(ordered)-1)
        self.assertTrue(all(r['count']==5000 and r['calls']==10 and r['score_sha256']==report_sha for r in self.points))
        chosen,=[r for r in self.intervals if r['primary']]
        self.assertEqual(chosen['difference'],ctrls[primary]['delta'])
        self.assertEqual(chosen['approximate_t95'],ctrls[primary]['approximate_t95'])
        self.assertEqual(panel_rows(self.points,'pixart'),self.points)
        if alias:
            self.assertTrue(any(' = ' in r['label'] for r in self.points))
        # Rehash a forged FID in both public JSON files. Cached Gaussian recomputation must still reject it.
        report['scores'][candidate]['fid']+=5.
        altered=save(path,report)
        save(done,dict(plot.read(done),confirmation=altered))
        with self.assertRaisesRegex(ValueError,'verified source banks'):
            self.collect()
        self.assertEqual(compute.call_count,11)

    def test_measured_coordinate_final_and_paired_cache(self):
        self.terminal_fixture(final,final.FINAL,chart.COORD_FINAL)

    def test_measured_reference_final_merges_aliased_controls(self):
        self.terminal_fixture(reference,reference.ROLES,chart.REF_FINAL,alias=True)

    def test_completed_5000_precedes_ordinary400_in_main_figure(self):
        def point(protocol,count):
            return dict(protocol=protocol,model='pixart',count=count,method='one',calls=10,
                        seconds=1.53,fid=10.,quality_manifest_sha256='rows',ids_sha256='ordered',
                        steps=20,resolution=1024)
        ordinary_row=point(chart.ORDINARY,400)
        self.assertEqual(panel_rows([ordinary_row],'pixart'),[ordinary_row])
        for protocol in (chart.COORD_FINAL,chart.REF_FINAL):
            row=point(protocol,5000)
            self.assertEqual(panel_rows([ordinary_row,row],'pixart'),[row])


if __name__=='__main__':
    unittest.main()
