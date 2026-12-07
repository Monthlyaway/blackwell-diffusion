"""CPU checks for FID140 selection, alias-aware rendering and matched ordinary clocks."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,main
from unittest.mock import patch

import numpy as np

import pixart_pooled_physical_fid as pooled


class PooledFIDTest(TestCase):
    def test_actual_joint_fid_and_tie_order(self):
        rng=np.random.default_rng(1248)
        g=rng.normal(size=(40,6)).astype('float32')
        q=rng.normal(size=(100,6)).astype('float32')
        r=rng.normal(size=(2500,6)).astype('float32')
        points={pooled.CENTER:'center',pooled.PRIOR:'update',pooled.LINE:'update'}
        fit={'center':g+1.,'update':g+.05}
        query={'center':q+.5,'update':q-.02}
        scores,winner=pooled.scored_points(pooled.ELIGIBLE,points,fit,query,r)
        self.assertEqual(winner,pooled.PRIOR)
        for role,signature in points.items():
            x=np.concatenate([fit[signature],query[signature]])
            self.assertAlmostEqual(scores[role]['fid140_real2500'],pooled.fid_terms(x,r)['fid'],places=10)
            self.assertEqual(scores[role]['pooled_features_sha256'],pooled.data.array_sha(x))
        self.assertNotAlmostEqual(scores[pooled.CENTER]['fid140_real2500'],
                                  (40*scores[pooled.CENTER]['fid40_real2500']+100*scores[pooled.CENTER]['fid100_real2500'])/140,places=4)
        points={a:'update' for a in pooled.ELIGIBLE}
        self.assertEqual(pooled.scored_points(pooled.ELIGIBLE,points,fit,query,r)[1],pooled.CENTER)

    def test_only_unseen_pooled_bank_can_be_generated(self):
        physical={pooled.POOL:'y',pooled.LINE:'x',pooled.PRIOR:'x',pooled.CENTER:'c',pooled.BASE:'s'}
        catalog={k:object() for k in ('x','c','s')}
        missing,reps,mapping=pooled.route_winner(physical,catalog)
        self.assertEqual(missing,[pooled.POOL])
        self.assertEqual(reps,[pooled.POOL,pooled.LINE,pooled.CENTER,pooled.BASE])
        self.assertEqual(mapping[pooled.PRIOR],pooled.LINE)
        self.assertFalse(pooled.route_winner(dict(physical,pooled='x'),catalog)[0])
        del catalog['c']
        with self.assertRaisesRegex(ValueError,'previously published'):
            pooled.route_winner(physical,catalog)

    def test_verified_same_session_clock_requires_every_physical_hash(self):
        rows=[dict(id=str(i),seed=i,category='a') for i in range(400)]
        arms=['a','b','c']
        medians={'a':1.,'b':2.,'c':3.}
        clock=dict(run='old',order=pooled.grid.timing_order(rows,arms),warmup=3,timed=10,median_seconds=medians,
                   samples={a:[dict(id=r['id'],seed=r['seed'],seconds=medians[a]) for r in rows[3:13]] for a in arms})
        with TemporaryDirectory() as directory,patch.object(pooled.parent,'ROOT',Path(directory)):
            path=Path(directory)/'clock.json'
            path.write_text(json.dumps(clock))
            ptr=dict(path='clock.json',sha256=pooled.digest(path),session='old',arm={'x':'a','y':'b','z':'c'},seconds={'x':1.,'y':2.,'z':3.})
            existing={'x':'A','y':'B','z':'C'}
            desired=dict(p='A',line='A',svd='B',center='C')
            reused=pooled.covered_clock(rows,desired,ptr,existing)
            self.assertEqual(reused['seconds'],dict(p=1.,line=1.,svd=2.,center=3.))
            self.assertEqual(reused['new_timed_calls'],0)
            self.assertIsNone(pooled.covered_clock(rows,dict(desired,p='not_in_session'),ptr,existing))
            path.write_text('changed')
            with self.assertRaisesRegex(ValueError,'archive changed'):
                pooled.covered_clock(rows,desired,ptr,existing)

    def test_split_identity_guard(self):
        rows=[dict(id=str(i),prompt=f'ID {i}') for i in range(3040)]
        parts=rows[:40],rows[40:140],rows[140:540],rows[540:]
        pooled.require_panels(*parts)
        parts[1][0]['prompt']='ID 0'
        with self.assertRaisesRegex(ValueError,'disjoint'):
            pooled.require_panels(*parts)


if __name__=='__main__':
    main()
