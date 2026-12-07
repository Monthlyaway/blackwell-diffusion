"""Exercise rank selection, cohort isolation, and search/confirmation replay without a GPU."""
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

import numpy as np

import pixart_rank_fid as study


class DirectRankTests(unittest.TestCase):
    def test_finite_argmin_and_deduplication(self):
        score = {a:{'fid':30.} for a in study.ARMS}
        self.assertEqual(study.select(score), 'r16')
        for winner in study.ARMS:
            self.assertEqual(study.select(score | {winner:{'fid':29.}}), winner)
            self.assertEqual(study.confirmation_arms(winner), list(dict.fromkeys(('r16','r32',winner))))
        for bad in (np.nan, np.inf, -np.inf):
            with self.assertRaisesRegex(ValueError, 'finite'):
                study.select(score | {'mix':{'fid':bad}})
        with self.assertRaisesRegex(ValueError, 'three'):
            study.select({'r16':score['r16']})

    def test_disjoint_prompts_and_reference_bytes(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'source.zip'
            left = dict(id='mjhq:a', filename='a', category='art', prompt='ABC, 123!', seed=3)
            right = dict(id='mjhq:b', filename='b', category='art', prompt='different', seed=3)
            with ZipFile(path,'w') as z:
                z.writestr('art/a.jpg', b'first')
                z.writestr('art/b.jpg', b'second')
                z.writestr('art/c.jpg', b'first')
            with ZipFile(path) as z:
                def audit(candidate):
                    return study.disjoint(study.row_keys([left],z), study.row_keys([candidate],z), 'fixture')
                self.assertFalse(any(audit(right).values()))
                for bad in (right | {'id':'mjhq:a'}, right | {'prompt':'abc 123'},
                            right | {'id':'mjhq:c', 'filename':'c'}):
                    with self.assertRaisesRegex(ValueError, 'Overlapping'):
                        audit(bad)

    def test_frozen_registration_is_cpu_only(self):
        with patch.object(study,'Deployment') as model, patch.object(study,'donor') as scored:
            plan, panels, state = study.register(verify=True)
        model.assert_not_called()
        scored.assert_not_called()
        self.assertEqual([len(panels[k]) for k in ('search','confirm')], [100,400])
        self.assertEqual(len(plan['overlap_counts']),9)
        self.assertTrue(all(all(v==0 for v in counts.values()) for counts in plan['overlap_counts'].values()))
        self.assertEqual(set(plan['state_fingerprints'].values()),{x['state_fingerprint'] for x in state['states'].values()})
        self.assertEqual(plan['search_tie_order'],list(study.ARMS))

    def test_registered_donor_banks_bind_pngs_and_rows_without_scoring(self):
        rows = study.read(study.parent.OUT/'confirm.json')
        folder = study.DONOR
        ex = study.read(folder/'execution.json')
        self.assertIs(ex['deterministic_reduction'],False)
        run = study.digest(folder/'execution.json')
        hashes = []
        pngs = []
        for row in rows:
            p = folder/'rows'/(row['filename']+'.json')
            receipt = study.read(p)
            image = folder/'images'/study.joint.BASE/(row['filename']+'.png')
            self.assertEqual((receipt['id'],receipt['seed'],receipt['run']), (row['id'],row['seed'],run))
            self.assertEqual(receipt['images'][study.joint.BASE],study.digest(image))
            hashes.append(study.digest(p))
            pngs.append(image)
        scorer = study.joint.choice.policy()
        for name, paths in [(study.joint.BASE,pngs),('reference',[Path(r['reference_image']) for r in rows])]:
            meta = scorer | dict(run=run,source=name,ordered_receipts_sha256=study.objhash(hashes))
            cache = folder/'features'/(name+'.npz')
            self.assertEqual(study.digest(cache),study.REGISTERED[cache])
            self.assertEqual(study.verified_bank(cache,rows,paths,meta).shape,(400,2048))

    def test_replay_scores_images_timing_and_frozen_winner(self):
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            out = Path(tmp)
            stack.enter_context(patch.object(study,'OUT',out))
            stack.enter_context(patch.object(study.parent,'runtime'))
            stack.enter_context(patch.object(study.weights,'validate_readback'))
            stack.enter_context(patch.object(study,'Deployment',side_effect=lambda arms, s:Mock(proofs={a:a for a in arms})))
            study.joint.bind(out/'protocol.json',{'mock':True})
            features = np.random.default_rng(7853).normal(size=(20,2048)).astype(np.float32)
            # Shift one coordinate only. The exact generated-real FID is the squared shift.
            def fixture_bank(arm):
                x = features.copy()
                x[:,0] += {'mix':0.,'r16':.25,'r32':.5}[arm]
                return x
            no_donor = stack.enter_context(patch.object(study,'donor',return_value=(fixture_bank('r32'),{'fixture':True})))
            real_measure = study.grid.measure
            real_benchmark = study.grid.benchmark
            policy = {'mode':'clean','fixture':True}
            plan = dict(panels={'search':{'mock':'search'},'confirm':{'mock':'confirm','groups':'test'}},weights={'fixture':True},
                        scorer=policy,state_fingerprints={a:a for a in study.ARMS})
            def rows(stage):
                return [dict(id=stage+str(i),filename=stage+str(i),category='fixture',seed=i,
                             reference_image=str(out/(stage+str(i)+'.jpg'))) for i in range(len(features))]
            # Build small offline fixtures in the exact on-disk schema of the ordinary measurement reader.
            def measurements(folder, rows, arms, run, scoring, deployment):
                if deployment is not None:
                    orders = study.grid.orders(rows,arms,'masked-kv/'+folder.name)
                    receipts = []
                    paths = {a:[] for a in ['reference',*arms]}
                    for row in rows:
                        ref = Path(row['reference_image'])
                        ref.write_bytes(row['id'].encode())
                        paths['reference'].append(ref)
                        ids = {}
                        for a in arms:
                            p = folder/'images'/a/(row['filename']+'.png')
                            p.parent.mkdir(parents=True,exist_ok=True)
                            p.write_bytes((a+row['id']).encode())
                            paths[a].append(p)
                            ids[a] = study.digest(p)
                        receipt = folder/'rows'/(row['filename']+'.json')
                        study.joint.bind(receipt,dict(run=run,id=row['id'],seed=row['seed'],order=orders[row['id']],images=ids))
                        receipts.append(study.digest(receipt))
                    (folder/'features').mkdir()
                    for a,files in paths.items():
                        provenance = scoring | dict(run=run,source=a,ordered_receipts_sha256=study.objhash(receipts),
                                                    image_hashes=[study.digest(p) for p in files])
                        np.savez(folder/'features'/(a+'.npz'), features=features if a=='reference' else fixture_bank(a),
                                 ids=np.array([r['id'] for r in rows]), provenance=json.dumps(provenance,sort_keys=True))
                return real_measure(folder,rows,arms,run,scoring,None)
            def timings(folder, deployment, rows, arms, run):
                if deployment is not None:
                    sec = {a:1.+j/10 for j,a in enumerate(arms)}
                    payload = dict(run=run,warmup=3,timed=10,order=study.grid.timing_order(rows,arms),median_seconds=sec,
                        samples={a:[dict(id=r['id'],seed=r['seed'],seconds=sec[a]) for r in rows[3:13]] for a in arms})
                    study.joint.bind(folder/'latency.json',payload)
                return real_benchmark(folder,None,rows,arms,run)
            stack.enter_context(patch.object(study.grid,'measure',side_effect=measurements))
            stack.enter_context(patch.object(study.grid,'benchmark',side_effect=timings))
            search = study.measure('search',rows('search'),plan,{})
            self.assertEqual(search['selected'],'mix')
            no_donor.assert_not_called()
            confirmation = study.measure('confirm',rows('confirm'),plan,{},selected=search['selected'])
            self.assertEqual(set(confirmation['feature_sha256']), {'reference','r16','mix'})
            self.assertEqual(set(confirmation['median_seconds']),set(study.ARMS))
            self.assertAlmostEqual(confirmation['paired']['r16']['full']['delta']['fid'],-.25**2,places=5)
            self.assertEqual(study.measure('search',rows('search'),plan,{},verify=True),search)
            self.assertEqual(study.measure('confirm',rows('confirm'),plan,{},selected='mix',verify=True),confirmation)
            study.publish(confirmation)
            self.assertGreater((out/'fid_latency.png').stat().st_size,1000)
            self.assertIn('FID400',(out/'report.md').read_text())
            selected_path = out/'search/selection.json'
            original = selected_path.read_bytes()
            selected_path.write_text(json.dumps(search | {'selected':'r32'}))
            with self.assertRaisesRegex(ValueError,'disagree'):
                study.measure('search',rows('search'),plan,{},verify=True)
            selected_path.write_bytes(original)
            (out/'search/images/mix/search0.png').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'image or receipt changed'):
                study.measure('search',rows('search'),plan,{},verify=True)


if __name__ == '__main__':
    unittest.main()
