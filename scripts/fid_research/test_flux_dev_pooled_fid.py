"""CPU regressions for selection by the pooled feature distribution and held-out reuse."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

import flux_dev_pooled_fid as study
from search_fid_features import fid_terms


class PooledGainTests(TestCase):
    def test_two_panels_are_scored_jointly(self):
        # Both arms have individually displaced half panels. Reversing the order of the two
        # generated halves of one arm leaves its full empirical distribution exact.
        ref=np.array([[-2.,0.],[-1.,0.],[1.,1.],[2.,1.]])
        before={study.UNIT:ref[:2]+.5,study.CHALLENGER:ref[2:]}
        after={study.UNIT:ref[2:]+.5,study.CHALLENGER:ref[:2]}
        scores,best=study.pooled_scores(before,after,ref)
        self.assertEqual(best,study.CHALLENGER)
        self.assertAlmostEqual(scores[best]['pooled'],0.)
        self.assertAlmostEqual(scores[study.UNIT]['pooled'],fid_terms(ref+.5,ref)['fid'])
        self.assertGreater(scores[best]['first']+scores[best]['second'],scores[best]['pooled'])

    def test_tie_retains_original_and_nonunit_can_be_screened(self):
        ref=np.arange(16,dtype=float).reshape(8,2)
        both={study.UNIT:ref[:4],study.CHALLENGER:ref[:4]}
        self.assertEqual(study.pooled_scores(both,both,ref)[1],study.UNIT)
        rows=[dict(gains=g,fid128_real2500=f) for g,f in (([1,1],1.),([1.1,1],2.),([1,.9],2.))]
        self.assertIs(study.screening.best_adjustment(rows),rows[1])
        with self.assertRaises(ValueError):
            study.screening.best_adjustment([*rows,rows[1]])

    def test_confirm_identical_winner_needs_no_cuda_or_new_timing(self):
        with TemporaryDirectory() as tmp:
            from search_flux_gains import save
            from pixart_last_step_fit import read
            root=Path(tmp)
            old=root/'old'
            out=root/'new'
            train,hold=root/'train.json',root/'hold.json'
            rows=[dict(id=str(i),seed=i,filename=str(i)) for i in range(256)]
            save(train,rows[:128])
            save(hold,rows)
            config=dict(search=dict(path=str(train)),confirm=dict(path=str(hold),selected_rows_sha256='ids'))
            save(old/'design.json',config)
            save(old/'confirmation.json',{})
            save(old/'latency.json',{})
            save(out/'selection.json',dict(gains=[1.,1.]))
            real=np.random.default_rng(1).normal(size=(256,4))
            native=real+.1
            p={study.UNIT:[1.,1.],study.MATCHED:[1.,1.]}
            lengths={study.UNIT:.8,study.MATCHED:.8}
            prior=(p,{study.BASE:native},{study.BASE:{'path':'existing','sha256':'hash'}},lengths,real,'reference')
            with patch.object(study,'OUT',out),patch.object(study,'SOURCE',old),patch.object(study.panel,'ROOT',root), \
                 patch.object(study,'fit',return_value=read(out/'selection.json')),patch.object(study,'prior_panel',return_value=prior), \
                 patch.object(study,'NativeGains',side_effect=AssertionError('GPU requested')), \
                 patch.object(study.images,'benchmark',side_effect=AssertionError('Redundant benchmark')):
                study.confirm('test')
                report=read(out/'completion.json')
                self.assertEqual(report['new_images'],0)
                self.assertTrue(report['reused_latency'])
                self.assertEqual(set(report['median_seconds'].values()),{.8})
                self.assertEqual(report['contrasts'][study.UNIT]['full']['difference'],0)


if __name__=='__main__':
    main()
