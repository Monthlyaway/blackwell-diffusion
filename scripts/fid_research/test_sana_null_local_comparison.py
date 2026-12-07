"""CPU regression for the registered four-arm rankings and independent comparator routing."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import sana_null_local_comparison as study

fid = study.fid


class NullLocalTest(unittest.TestCase):
    def test_published_search_binds_real_local_array_and_all_four_fids(self):
        plan = study.prepare()
        path = study.OUT/'selection.json'
        if not path.is_file():
            self.skipTest('FID128 not yet published')
        frozen = study.read(path)
        parent = study.read(fid.OUT/'selection.json')
        self.assertEqual(frozen['source_selection_sha256'],study.digest(fid.OUT/'selection.json'))
        obj = {arm:parent['scores'][arm]['fid'] for arm in study.ROLES}
        ranks,rho = study.ranking(plan['proxy_scores'],obj)
        self.assertEqual(frozen['scores'],ranks)
        self.assertEqual(frozen['spearman'],rho)
        self.assertEqual(frozen['roles'],dict(local=min(plan['proxy_scores'],key=plan['proxy_scores'].get),
                                              fid=min(obj,key=obj.get)))
        self.assertEqual(frozen['ids'],{k:plan['physical_sha256'][a] for k,a in frozen['roles'].items()})

    def test_ties_and_identical_constant_ranks(self):
        proxy = dict(zip(study.ROLES,[1.,1.,2.,3.]))
        ranks,rho = study.ranking(proxy,proxy)
        self.assertEqual(ranks['null']['local_rank'],1.5)
        self.assertAlmostEqual(rho,1)
        self.assertIsNone(study.ranking(dict.fromkeys(study.ROLES,0.),proxy)[1])

    def test_full_alias_and_real_new_arm_with_cpu_standins_for_render_and_clock(self):
        rows = [dict(id=str(i),category=str(i%10),seed=i) for i in range(400)]
        groups = fid.parent.groups(rows)
        ref = np.random.default_rng(115).standard_normal((400,3)).astype(np.float32)
        physical = {a:a+'sha' for a in study.ROLES}
        arrays = {arm:ref + shift for arm,shift in [('parent',.25),('positive',.2),('null',.18)]}
        for winner,local in [('parent','positive'),('positive','positive'),('positive','parent')]:
            with self.subTest(winner=winner,local=local), TemporaryDirectory() as td, ExitStack() as stack:
                root = Path(td)
                base = root/'null'
                out,depth,donor = base/'comparison',root/'depth',base/'confirm400'
                for obj,k,v in [(study,'OUT',out),(fid,'OUT',base),(fid,'ROOT',root),(fid.depth,'OUT',depth)]:
                    stack.enter_context(patch.object(obj,k,v))
                plan = dict(physical_sha256=physical)
                chosen = dict(roles=dict(fid=winner,local=local),ids=dict(fid=physical[winner],local=physical[local]),
                              source_selection_sha256='upstream_selection')
                arms, source, timed = study.route(chosen['roles'],physical)
                spec = dict(scorer={},groups_sha256=fid.objhash(groups.tolist()))
                stack.enter_context(patch.object(fid,'execute'))
                stack.enter_context(patch.object(fid,'register',return_value=(None,rows,None,None,None,spec,None)))
                rendered = []
                def measure(folder,rs,selected,run,scorer,deployment):
                    self.assertEqual(rs,rows)
                    if deployment is not None:
                        rendered.extend(selected)
                    features = {'reference':ref,**{s:arrays[s] for s in selected}}
                    if folder==out/'local400' and not (folder/'features').is_dir():
                        self.assertIsNotNone(deployment)
                        (folder/'features').mkdir()
                    return features,dict(run=run,n=len(rs),feature_sha256={s:'sig'+s for s in features},
                                         scores={s:fid.parent.fid_terms(f,ref) for s,f in features.items() if s!='reference'})
                stack.enter_context(patch.object(fid.parent,'measure',side_effect=measure))
                stack.enter_context(patch.object(fid,'Deployment'))
                stack.enter_context(patch.object(fid.inherited,'device_binding'))
                clocks=[]
                def benchmark(folder,deployment,rs,selected,run):
                    if deployment is not None:
                        clocks.extend(selected)
                        fid.record(folder/'latency.json',dict(run=run))
                    self.assertEqual(study.read(folder/'latency.json')['run'],run)
                    return {s:1. + i/10 for i,s in enumerate(selected)}
                stack.enter_context(patch.object(fid.parent,'benchmark',side_effect=benchmark))
                fid.record(out/'selection.json',chosen)
                with self.assertRaises(FileNotFoundError):
                    study.confirm(plan,chosen,False)
                fid.record(depth/'line_selection.json',{'frozen':True})
                ex=dict(gpu='5090',embeddings_sha256='embed',references_sha256='ref',
                        arms=arms,physical={a:physical[a] for a in arms})
                fid.record(donor/'execution.json',ex)
                run=study.digest(donor/'execution.json')
                _,report=measure(donor,rows,arms,run,None,None)
                fid.record(donor/'latency.json',dict(run=run))
                fid.record(base/'confirmation.json',dict(**report,median_seconds={a:1.25 for a in arms}))
                fid.record(base/'completion.json',dict(status='measured',n=400,selected=winner,new_quality_images=400*len(arms),
                           selection_sha256='upstream_selection',confirmation_sha256=study.digest(base/'confirmation.json')))
                result=study.confirm(plan,chosen,False)
                self.assertEqual(rendered,[] if source else [local])
                self.assertEqual(clocks,timed)
                self.assertEqual(result['work']['new_quality_images'],0 if source else 400)
                self.assertEqual(result['work']['new_timing_calls'],13*len(timed))
                self.assertEqual(result['physical_alias'],not timed)
                contrast=result['contrast_fid_minus_local']
                expected=fid.parent.fid_terms(arrays[winner],ref)['fid']-fid.parent.fid_terms(arrays[local],ref)['fid']
                self.assertAlmostEqual(contrast['full']['delta']['fid'],expected)
                self.assertEqual(len(contrast['leave_group_out']),10)
                if not timed:
                    self.assertEqual(contrast['intervals']['fid']['approximate_t95'],[0.,0.])
                    self.assertEqual(result['median_seconds'],{'fid':1.25,'local':1.25})
                self.assertEqual(study.confirm(plan,chosen,True),result)
                altered=dict(result,physical_alias=not result['physical_alias'])
                fid.record(out/'confirmation.json',altered)
                with self.assertRaises(ValueError):
                    study.confirm(plan,chosen,True)


if __name__=='__main__':
    unittest.main()
