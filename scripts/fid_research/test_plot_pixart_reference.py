"""Exercise PixArt's prospective ordinary FID800 third arm against both shared controls."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.stats import t

import plot_fid_latency as plot
import pixart_reference_confirm as confirm
from pixart_last_step_paired2000 import groups
from test_plot_sana_radius import bank, save, ZeroRealMetrics


class PlotReference800(unittest.TestCase):
    def test_shared_controls_and_both_intervals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            site, previous, fit = [root/k for k in ('test','previous','fit')]
            cohort = [dict(id=str(i), filename=str(i), seed=i, category=str(i%10)) for i in range(800)]
            ids = [r['id'] for r in cohort]
            for folder in (previous, site):
                save(folder/'manifest.json',cohort)
            save(previous/'preregistration.json',{})
            save(previous/'completion.json',{})
            save(site/'implementation.json',{})
            selection = dict(run_independent=False, checkpoint_sha256='fit')
            save(fit/'selection.json',selection)
            panel = plot.digest(site/'manifest.json')
            labels = groups(cohort)
            design = dict(prior_protocol_sha256=plot.digest(previous/'preregistration.json'), manifest_sha256=panel,
                          deletion_groups_sha256=plot.compact_hash(labels.tolist()), scoring={'mode':'clean'})
            save(site/'preregistration.json',{'design':design})
            identity = dict(preregistration_sha256=plot.digest(site/'preregistration.json'),
                            implementation_sha256=plot.digest(site/'implementation.json'), checkpoint_sha256='fit',
                            selection_sha256=plot.digest(fit/'selection.json'))
            prior_rows = []
            output, contrasts, pending, rejected = [], [], [], []
            def collect():
                output[:] = list(prior_rows)
                contrasts.clear()
                pending.clear()
                rejected.clear()
                plot.pixart_reference800(ZeroRealMetrics(),output,contrasts,pending,rejected)
            with patch.multiple(plot,ROOT=root), patch.multiple(confirm,OUT=site,PRIOR=previous,FIT=fit,
                                                               winner=lambda:(selection,{})):
                collect()
                self.assertEqual((len(pending),len(output)),(1,0))
                save(site/'completion.json',dict(identity,status='not_advanced',rendered=0))
                collect()
                self.assertEqual((len(rejected),len(output)),(1,0))
                selection['run_independent'] = True
                save(fit/'selection.json',selection)
                identity['selection_sha256'] = plot.digest(fit/'selection.json')
                coords = np.linspace(-1,1,800).astype('f')
                vectors = dict(reference=0*coords, original=coords+3, prior_shrink=coords+2, ordinary_last_step=coords+1)
                def fid(v):
                    v = v.astype('d')
                    return float(v.mean()**2+v.var(ddof=1))
                scores = {k:dict(fid=fid(v)) for k,v in vectors.items() if k!='reference'}
                roles = [('original','original','svd'),('prior_shrink','ordinary_last_step','deployed'),('reference','reference',None)]
                hashes = {}
                for role, filename, method in roles:
                    sha = bank(previous/'features'/(filename+'.npz'),ids,vectors[role],{})
                    hashes[filename] = sha
                    if method:
                        prior_rows.append(dict(model='pixart',protocol='shrunk800',method=method,quality_manifest_sha256=panel,
                            parameters_json=json.dumps(dict(features_sha256=sha)),fid=scores[role]['fid'],
                            seconds=2.,min_seconds=1.9,max_seconds=2.1,steps=20,resolution=1024,count=800,
                            label=role,style='svd' if method=='svd' else 'gain'))
                save(site/'execution.json',dict(identity,gpu='RTX 5090',controls_sha256=hashes,
                        prior_completion_sha256=plot.digest(previous/'completion.json')))
                run = plot.digest(site/'execution.json')
                receipts, image_hashes = [], []
                for i,r in enumerate(cohort):
                    path = site/'rows'/(r['filename']+'.json')
                    image_hashes.append(str(i))
                    save(path,dict(run=run,id=r['id'],seed=r['seed'],same_trajectory_replay_checked=i<2,png_sha256=str(i)))
                    receipts.append(plot.digest(path))
                receipt = plot.compact_hash(receipts)
                sha = bank(site/'features/ordinary_last_step.npz',ids,vectors['ordinary_last_step'],dict(
                    mode='clean',run=run,source='ordinary_last_step',ordered_receipts_sha256=receipt,image_hashes=image_hashes))
                stats, differences = {}, {}
                x = vectors['ordinary_last_step']
                for control in ('original','prior_shrink'):
                    y = vectors[control]
                    delta = fid(x)-fid(y)
                    omitted = np.array([fid(x[labels!=g])-fid(y[labels!=g]) for g in range(10)])
                    width = t.ppf(.975,9)*np.sqrt(.9*np.square(omitted-omitted.mean()).sum())
                    stats[control] = dict(full=dict(delta=dict(fid=delta)),leave_group_out=[dict(delta=dict(fid=k)) for k in omitted],
                                          intervals=dict(fid=dict(approximate_t95=[delta-width,delta+width])))
                    differences[control] = delta
                q = dict(n=800,run=run,controls_sha256=hashes, ordered_receipts_sha256=receipt,
                         candidate_sha256=sha,scores=scores,contrasts=stats)
                save(site/'fid.json',q)
                timing = {k:[dict(id=r['id'],seed=r['seed'],seconds=v) for r in cohort[3:13]]
                          for k,v in [('original',2.),('ordinary_last_step',2.02)]}
                save(site/'latency.json',dict(run=run,device='RTX 5090',batch=1,warmup=3,timed=10,samples=timing,
                                               median_seconds={k:v[0]['seconds'] for k,v in timing.items()}))
                final = dict(identity,status='measured',rendered=800,run=run,fid_sha256=plot.digest(site/'fid.json'),
                             latency_sha256=plot.digest(site/'latency.json'),candidate_over_svd32_latency=1.01,
                             ordinary_deltas=differences,eligible_for_larger_final=True)
                save(site/'completion.json',final)
                collect()
                self.assertEqual([r['method'] for r in output], ['svd','deployed','large_real'])
                self.assertEqual([(v['candidate'],v['baseline']) for v in contrasts], [('large_real','svd'),('large_real','deployed')])
                self.assertEqual((output[-1]['fid'],output[-1]['seconds']), (fid(x),2.02))
                plot.render(output,contrasts,root)
                self.assertGreater((root/'fid_latency.png').stat().st_size, 5000)
                q['contrasts']['prior_shrink']['intervals']['fid']['approximate_t95'] = [5,5]
                save(site/'fid.json',q)
                save(site/'completion.json',dict(final,fid_sha256=plot.digest(site/'fid.json')))
                with self.assertRaisesRegex(ValueError,'paired interval'):
                    collect()


if __name__=='__main__':
    unittest.main()
