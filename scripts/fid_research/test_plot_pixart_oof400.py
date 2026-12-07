"""Audit real publication formats using synthetic features and a frozen OOF = SVD32 physical alias."""
from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import plot_fid_latency as plot
import plot_pixart_oof400 as chart
import pixart_oof_confirm400 as study
from pixart_last_step_paired2000 import groups
from pixart_terminal_gradient import digest, record
from test_pixart_oof_confirm400 import fit_files


class OOFPlotTest(unittest.TestCase):
    def test_measured_aliased_primary_and_integrity(self):
        with TemporaryDirectory() as tmp, ExitStack() as ctx:
            base=Path(tmp)
            full,fit,out,parent=[base/k for k in ('full','fit','confirm','parent')]
            for k,v in [('FULL',full),('FIT',fit),('OUT',out),('PARENT',parent)]:
                ctx.enter_context(patch.object(study,k,v))
            ctx.enter_context(patch.object(plot,'rel',lambda p:str(Path(p).relative_to(base))))
            def load(path):
                with np.load(path,allow_pickle=False) as f:
                    return f['ids'],f['features'],json.loads(str(f['meta']))
            ctx.enter_context(patch.object(plot,'feature_data',side_effect=load))
            ctx.enter_context(patch.object(study.ordinary,'ordinary',return_value=Image.new('RGB',(2,2))))
            metrics=SimpleNamespace(values={},fid=lambda a,b:plot.fid_terms(a[1],b[1])['fid'])
            points,pairs,pending=[],[],[]
            chart.collect(plot,metrics,points,pairs,pending)
            self.assertEqual((len(points),len(pairs),len(pending)),(0,0,1))
            rows=[dict(id=f'id{i}',seed=i,filename=f'f{i}',category=str(i%10),reference_image=str(base/'ref.png')) for i in range(400)]
            Image.new('RGB',(2,2)).save(rows[0]['reference_image'])
            labels=groups(rows)
            record(out/'manifest.json',rows)
            plan=dict(**fit_files(full,fit,0),arms=study.ROLES,manifest_sha256=digest(out/'manifest.json'),scoring=dict(mode='clean'),
                      ids_sha256=study.objhash([r['id'] for r in rows]),group_sha256=study.objhash(labels.tolist()))
            record(out/'protocol.json',dict(design=plan))
            record(out/'implementation.json',dict(source_state='state',protocol_sha256=digest(out/'protocol.json'),preflight_sha256=digest(fit/'preflight.json')))
            roles,physical=study.freeze(plan)
            arms=list(physical)
            order=study.orders(rows,arms,'oof400/ordinary')
            record(out/'generation_order.json',order)
            record(out/'execution.json',dict(protocol_sha256=digest(out/'protocol.json'),implementation_sha256=digest(out/'implementation.json'),
                selection_sha256=digest(out/'selection.json'),state='state',gpu='5090',order_sha256=digest(out/'generation_order.json'),
                reference_rows_sha256=study.objhash([digest(Path(r['reference_image'])) for r in rows])))
            run=digest(out/'execution.json')
            record(parent/'fit_manifest.json',rows[:2])
            record(out/'equivalence.json',dict(run=run,checked={k:[r['id'] for r in rows[:2]] for k in arms},exact=['native FF','latent','decoded','RGB']))
            with redirect_stdout(io.StringIO()):
                receipt=study.render(None,None,rows,order,run)
            rg=np.random.default_rng(2)
            def cache(path,_ev,panel,images,policy,meta):
                x=rg.normal(size=(400,4))
                path.parent.mkdir(parents=True,exist_ok=True)
                np.savez(path,ids=[r['id'] for r in panel],features=x,meta=json.dumps(dict(**meta,**policy,image_hashes=[digest(p) for p in images])))
                return x
            with patch.object(study,'cache_features',side_effect=cache):
                study.score(rows,labels,roles,arms,run,receipt,plan['scoring'],None)
            timings={}
            for name,part in [('warmup',rows[:3]),('timed',rows[3:13])]:
                timings.update(study.orders([dict(r,category='timing') for r in part],arms,'latency/'+name))
            med={k:float(i+1) for i,k in enumerate(arms)}
            record(out/'latency.json',dict(run=run,warmup=3,timed=10,median_seconds=med,order=timings,
                   samples={k:[dict(id=r['id'],seed=r['seed'],seconds=v) for r in rows[3:13]] for k,v in med.items()}))
            fields=['protocol','selection','equivalence','fid','latency']
            marker=dict(run=run,status='measured',n=400,role_to_arm=roles,unique_arms=2,ordinary_images=800,
                        **{k+'_sha256':digest(out/(k+'.json')) for k in fields})
            record(out/'completion.json',marker)
            chart.collect(plot,metrics,points,pairs,[])
            self.assertEqual((len(points),len(pairs)),(2,3))
            self.assertEqual(sum(c['primary'] for c in pairs),1)
            self.assertEqual(next(c for c in pairs if c['contrast']==study.OOF+'_minus_'+study.BASE)['approximate_t95'],[0.,0.])
            self.assertEqual([r['seconds'] for r in points],[1.,2.])
            (out/'ordinary/svd32/f3.png').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'RGB endpoint'):
                chart.collect(plot,metrics,[],[],[])


if __name__=='__main__':
    unittest.main()
