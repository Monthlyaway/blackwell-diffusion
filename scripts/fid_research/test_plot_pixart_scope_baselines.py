"""Exercise the completed supplementary panel with a disposable CPU feature fixture."""
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import plot_fid_latency as plot
import plot_pixart_scope_baselines as chart
import pixart_scope_baselines400 as study


class ScopePlot(unittest.TestCase):
    def test_common_latency_reused_parent_quality_and_all_ratios(self):
        def save(path,obj):
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps(obj))
            return plot.digest(path)
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as ctx:
            top = Path(tmp)
            root,parent = top/'scope',top/'parent'
            relative = lambda p:str(Path(p).relative_to(top))
            for module,name,value in ((study,'OUT',root),(study,'PARENT',parent),(plot,'ROOT',top),(plot,'rel',relative)):
                ctx.enter_context(patch.object(module,name,value))
            cohort = [dict(id=f'row{i}',category=str(i%10),filename=str(i),seed=i) for i in range(400)]
            labels = study.groups(cohort)
            roles = {k:k for k in ['fid','kid','svd32',*study.NEW]}
            weights = {k:k for k in roles if k not in study.NEW}
            arms = list(roles)
            parent_sha = save(parent/'execution.json',{'model':'fixture'})
            selection_sha = save(parent/'selection.json',{'roles':roles})
            pc = save(parent/'completion.json',{'run':parent_sha})
            manifest_sha = save(parent/'manifest.json',cohort)
            gen = study.orders(cohort,list(study.NEW),'scope_baselines/generate')
            timed = study.timing_order(cohort,arms)
            plan = dict(n=400,parent_run=parent_sha,parent_selection_sha256=selection_sha,weights=weights,
                        physical_arms=arms,manifest_sha256=manifest_sha,role_to_arm=roles,delete_labels_sha256=study.objhash(labels.tolist()),
                        timing_order_sha256=study.objhash(timed),generation_order_sha256=study.objhash(gen),scorer={})
            ps = save(root/'protocol.json',dict(design=plan))
            impl = save(root/'implementation.json',dict(protocol_sha256=ps))
            scopes = {k:dict(native=n,bf16=280-n) for k,n in [('bf16',0),(study.NEW[1],224),('svd32',280)]}
            run = save(root/'execution.json',dict(implementation_sha256=impl,parent_run=parent_sha,roles=roles,
                                                 scopes=scopes,weights=weights,gpu='5090 fixture'))
            rr = [save(root/'rows'/(r['filename']+'.json'),{'id':r['id']}) for r in cohort]
            receipt = study.objhash(rr)
            rates = {k:1.+j/10 for j,k in enumerate(arms)}
            samples = {k:[dict(id=r['id'],seed=r['seed'],seconds=v) for r in cohort[3:13]] for k,v in rates.items()}
            th = save(root/'latency.json',dict(run=run,order=timed,warmup=3,timed=10,samples=samples,median_seconds=rates))
            rng = np.random.default_rng(12)
            banks = {k:rng.normal(size=(400,3)) for k in ['reference',*arms]}
            sources = {}
            for k in banks:
                folder = root if k in study.NEW else parent
                path = folder/'features'/(k+'.npz')
                sources[k] = dict(path=relative(path),sha256=save(path,dict(role=k)))
            scores,pairs = study.estimates(banks,roles,labels,rates)
            evaluated = dict(run=run,n=400,protocol_sha256=ps,parent_completion_sha256=pc,roles=roles,
                          scopes=scopes,group_sha256=plan['delete_labels_sha256'],median_seconds=rates,
                          sources=sources,ordered_receipts_sha256=receipt,latency_sha256=th,
                          fid=scores,contrasts=pairs,speedup_vs_bf16={k:rates['bf16']/v for k,v in rates.items()})
            sh = save(root/'comparison.json',evaluated)
            end = dict(status='measured',n=400,new_images=800,run=run,implementation_sha256=impl,
                       latency_sha256=th,comparison_sha256=sh,unique_timed_arms=5)
            save(root/'completion.json',end)
            ctx.enter_context(patch.object(study,'parent_banks',side_effect=lambda *args:(
                {k:v for k,v in banks.items() if k not in study.NEW},{k:v for k,v in sources.items() if k not in study.NEW})))
            ctx.enter_context(patch.object(study,'row_ready',return_value=True))
            ctx.enter_context(patch.object(study,'verified_bank',side_effect=lambda *args:banks[args[0].stem]))
            points,contrasts,pending=[],[],[]
            chart.collect(plot,SimpleNamespace(values={}),points,contrasts,pending)
            self.assertEqual((len(points),len(contrasts),len(pending)),(5,10,0))
            self.assertEqual({p['timing_sha256'] for p in points},{th})
            self.assertEqual({p['method'] for p in points if json.loads(p['parameters_json'])['reused_quality']},set(weights))
            self.assertTrue(all(p['native_projection_count']==(280 if p['method'] in weights else scopes[p['method']]['native']) for p in points))
            self.assertTrue(all(p['speedup_vs_bf16']==rates['bf16']/rates[p['method']] for p in points))
            evaluated['contrasts']['fid_minus_bf16']['speedup_vs_control']+=.01
            end['comparison_sha256']=save(root/'comparison.json',evaluated)
            save(root/'completion.json',end)
            with self.assertRaisesRegex(ValueError,'scope comparison or timing'):
                chart.collect(plot,SimpleNamespace(values={}),[],[],[])


if __name__=='__main__':
    unittest.main()
