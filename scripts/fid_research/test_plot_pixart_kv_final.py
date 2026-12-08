"""Exercise pending, skipped and measured FID5000 output plus corruption rejection on CPU."""
from contextlib import ExitStack
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import pixart_kv_final5000 as final
import plot_fid_latency as plot
import plot_pixart_kv_final as chart
from plot_deployment_summary import draw, panel_rows
from test_plot_pixart_masked_kv import save


class TestFinalPlot(unittest.TestCase):
    def test_sources_gate_large_panel_and_corruption(self):
        with TemporaryDirectory() as tmp,ExitStack() as ctx:
            top=Path(tmp);root,parent,fit=[top/k for k in ('final','parent','fit')]
            manifest=top/'final5000.json'
            rows=[dict(id=f'r{i}',filename=str(i),category=str(i%10),seed=i) for i in range(5000)]
            ctx.enter_context(patch.multiple(final,OUT=root,MANIFEST=manifest,final_rows=lambda:rows))
            ctx.enter_context(patch.object(final.study,'OUT',parent))
            ctx.enter_context(patch.object(final.fit,'OUT',fit))
            ctx.enter_context(patch.object(plot,'rel',lambda p:str(Path(p).relative_to(top))))
            base,mixed=final.BASE,final.MIXED
            roles={base:base,'fid':'keys',mixed:mixed}
            arms=list(roles.values())
            phy={base:'matrix_0','keys':'matrix_1'}
            ckpt=fit/'weights.safetensors'
            ckpt.parent.mkdir(parents=True);ckpt.write_bytes(b'calibrated')
            figs=[]
            for name,label,style in [(base,'SVD32','svd'),('keys','FID pick (K=1, V=0)','gain'),(mixed,'BF16 text K/V','radius')]:
                figs.append(dict(protocol=chart.PARENT,model='pixart',method=name,label=label,style=style,seconds=1.,fid=3. if name==base else 2.,
                                 count=800,calls=10,quality_manifest_sha256='upstream',ids_sha256='ids',steps=20,resolution=1024))
            metric=plot.FeatureMetrics(top)
            full,paired,pending,rejected=list(figs),[],[],[]
            chart.collect(plot,metric,full,paired,pending,rejected)
            self.assertEqual(len(pending),1)
            spec=dict(n=5000,parent_protocol_sha256=save(parent/'protocol.json',{}),parent_implementation_sha256=save(parent/'implementation.json',{}),
                      final_manifest_sha256=save(manifest,rows),ordered_ids_sha256=final.study.objhash([r['id'] for r in rows]),
                      labels_sha256=final.study.objhash(final.study.groups(rows).tolist()),scorer={})
            ph=save(root/'protocol.json',spec)
            frozen=save(parent/'selection.json',dict(selected='keys',winner='keys',physical_sha256=phy,gains=[1.,0.]))
            for k in ('latency','completion'):
                save(parent/(k+'.json'),{'fixture':k})
            score={r:p['fid'] for r,p in zip(roles,figs)}
            sec=dict.fromkeys(roles,1.)
            def gate(advanced):
                vals={k:val for k,val in score.items()}
                if not advanced:
                    vals['fid']=score[base]
                full[1]['fid']=vals['fid']
                save(parent/'confirmation.json',dict(roles=roles,scores={a:dict(fid=vals[r]) for r,a in roles.items()}))
                decision=dict(protocol_sha256=ph,weights_sha256=phy,fit_checkpoint_sha256=plot.digest(ckpt),
                     roles=roles,winner='keys',gains=[1.,0.],fid800=vals,seconds800=sec,delta=vals['fid']-vals[base],latency_ratio=1.,advance=advanced,
                     parent_files_sha256={k:plot.digest(parent/(k+'.json')) for k in ('selection','confirmation','latency','completion')})
                return save(root/'selection.json',decision)
            det=gate(False)
            save(root/'completion.json',dict(n=0,status='not_advanced',protocol_sha256=ph,selection_sha256=det))
            chart.collect(plot,metric,full,paired,pending,rejected)
            self.assertEqual(rejected[0]['status'],'not_advanced')
            self.assertEqual(len(full),3)
            det=gate(True)
            run=save(root/'execution.json',dict(protocol_sha256=ph,selection_sha256=det,gpu='5090',arms=arms,roles=roles,weights_sha256=phy))
            x=np.random.default_rng(3).normal(size=(len(rows),6)).astype(np.float32)
            banks={'reference':x,**{a:x+j+1 for j,a in enumerate(arms)}}
            proof=dict(ordered_receipts_sha256='rows',feature_sha256={a:'hash'+a for a in banks},order_sha256='order')
            result=final.estimates({a:banks[a] for a in arms},x,final.study.groups(rows),roles)
            times={a:1+j/5 for j,a in enumerate(arms)}
            clock=save(root/'latency.json',dict(warmup=3,timed=10,run=run,order=final.study.timing_order(rows,arms),median_seconds=times,
                        samples={a:[dict(id=r['id'],seed=r['seed'],seconds=sec) for r in rows[3:13]] for a,sec in times.items()}))
            result.update(run=run,n=len(rows),roles=roles,median_seconds=times,latency_sha256=clock,selection_sha256=det,**proof)
            def seal():
                score=save(root/'confirmation.json',result)
                save(root/'completion.json',dict(n=5000,status='measured',protocol_sha256=ph,selection_sha256=det,
                     run=run,latency_sha256=clock,confirmation_sha256=score))
            seal()
            ctx.enter_context(patch.object(final,'banks_for',return_value=(dict(banks),proof)))
            chart.collect(plot,metric,full,paired,[],[])
            self.assertEqual([r['protocol'] for r in panel_rows(full,'pixart')],[chart.PANEL]*3)
            self.assertEqual([r['method'] for r in full[3:]],arms)
            self.assertEqual(len(paired),3)
            self.assertTrue(all(json.loads(p['parameters_json'])['trajectory']=='ordinary' for p in full[3:]))
            self.assertEqual([x['candidate'] for x in paired if x['primary']],['keys'])
            primary, = [d for d in paired if d['primary']]
            with patch.object(plot.plt.Axes,'annotate',autospec=True,side_effect=plot.plt.Axes.annotate) as annotations:
                draw(full,top,plot.STYLE,paired=paired)
            self.assertTrue(any('FID-selected K/V − SVD32' in call.args[1] for call in annotations.call_args_list))
            with (top/'fid_latency_main.csv').open() as f:
                displayed = [r for r in csv.DictReader(f) if r['kv_minus_svd32_fid']]
            self.assertEqual([r['method'] for r in displayed],['keys'])
            self.assertEqual(float(displayed[0]['kv_minus_svd32_fid']),primary['difference'])
            self.assertEqual([float(displayed[0][k]) for k in ('kv_minus_svd32_t95_lo','kv_minus_svd32_t95_hi')],
                             primary['approximate_t95'])
            with self.assertRaisesRegex(ValueError,'displayed banks or clock'):
                draw(full,top,plot.STYLE,paired=[dict(primary,timing_sha256='another-session')])
            result['scores']['keys']['fid']+=.05
            seal()
            with self.assertRaisesRegex(ValueError,'differs from measured features'):
                chart.collect(plot,metric,list(figs),[],[],[])


if __name__=='__main__':
    unittest.main()
