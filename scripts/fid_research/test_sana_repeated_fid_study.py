"""CPU-only chronology, paired contrast orientation and physical-selection tests."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import sana_repeated_fid_study as study


def save(path,value):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(value))
    return study.sha(path)


class SelectorStudy(unittest.TestCase):
    def test_real_matrix_selector_reversal_and_paired_sign(self):
        # The symmetric shift across passes is entirely stochastic mean variation.
        y=np.arange(6,dtype=float)[:,None]
        scores={a:study.math.score_passes(x1,x2,y) for a,x1,x2 in [('stock',y+.5,y+.5),
                ('static',y-1,y+1),('moment',y+2,y+2)]}
        picks=study.select(scores)
        self.assertEqual(picks,{'mean_fid':'stock','moment_fid':'static'})
        fids={'stock':2.,'static':3.,'moment':1.}
        ctl={'static_minus_stock':dict(value=1.,t95=[-.1,2.1],se=.5,deleted=[1.]*10)}
        comp=study.compare(dict(scores=scores,selectors=picks),fids,ctl)
        self.assertEqual(comp['primary']['t95'],[-.1,2.1])
        self.assertEqual(comp['regret'],{'mean_fid':1.,'moment_fid':2.})
        self.assertEqual(study.primary('stock','static',fids,ctl)['t95'],[-2.1,.1])
        self.assertAlmostEqual(comp['pairwise_margin_error']['mean_fid']['edges']['static_minus_stock']['error'],-.25)
        self.assertTrue(study.primary('stock','stock',fids,{})['structural_zero'])
        equal={a:scores['stock'] for a in study.ARMS}
        self.assertEqual(set(study.select(equal).values()),{'stock'})

    def test_fit_receipt_precedes_scoring_and_survives_replay(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            donor,src,out=[root/k for k in ('donor','source','output')]
            dp=save(donor/'selection.json',{})
            proto=save(src/'protocol.json',{})
            save(out/'protocol.json',{})
            save(out/'implementation.json',{})
            y=np.arange(12,dtype=float)[:,None]
            arms=dict(stock=np.stack((y+.5,y+.5)),static=np.stack((y-1,y+1)),moment=np.stack((y+2,y+2)))
            physical={a:'head-'+a for a in study.ARMS}
            derived={a:study.math.score_passes(v[0],v[1],y) for a,v in arms.items()}
            fids={k:{a:v['pass_fids'][i] for a,v in derived.items()} for i,k in enumerate(study.PASSES)}
            fids['mean']={a:v['mean_fid'] for a,v in derived.items()}
            sel=save(src/'selection.json',dict(fids=fids,protocol=proto,selected='stock',physical=physical['stock'],
                     processes={},sessions={k:{} for k in study.PASSES}))
            save(src/'both_selections.json',dict(static_study=sel,sibling=dp,static_winner='stock'))
            def data(p,*_):
                i=study.PASSES.index(p)
                return {a:v[i] for a,v in arms.items()},y
            rows=[dict(id=i) for i in range(len(y))]
            with patch.multiple(study,OUT=out,TARGET=src,DONOR=donor),patch.object(study,'manifest',return_value=rows), \
                    patch.object(study.banks,'search_data',side_effect=data):
                reg=dict(physical=physical,target_protocol=proto)
                initial=study.fit(reg)
                stamp=study.read(out/'fit_chronology.json')
                self.assertEqual(stamp['assessment'],'prospective')
                (src/'confirm/features').mkdir(parents=True)
                (src/'confirm/features/scored.npz').write_bytes(b'unopened')
                self.assertFalse(study.chronology()['demonstrably_before_scoring'])
                self.assertEqual(study.fit(reg),initial)
                self.assertEqual(study.read(out/'fit_chronology.json'),stamp)
                self.assertEqual(initial['selected_heads'],{'mean_fid':physical['stock'],'moment_fid':physical['static']})
                (out/'fit_chronology.json').unlink()
                study.fit(reg)
                self.assertNotEqual(study.read(out/'fit_chronology.json')['assessment'],'prospective')


if __name__=='__main__':
    unittest.main()
