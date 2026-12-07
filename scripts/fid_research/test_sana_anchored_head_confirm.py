"""CPU regressions for held-out physical aliasing, gate, counterbalancing and matched FID."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import sana_anchored_head_confirm as c


class AnchoredConfirm(unittest.TestCase):
    def setUp(self):
        self.words = {a:dict(weight=a,bias='stock') for a in c.ARMS}
        self.scores = {a:dict(fd520=v,fid120=100-v) for a,v in zip(c.ARMS,[102.,101.,100.],strict=True)}

    def test_only_unique_anchored_winner_consumes_new_images(self):
        plan = c.selection('anchored',self.scores,self.words)
        self.assertEqual((plan['anchored_alias'],plan['new_images'],plan['timed_arms']),(None,400,list(c.ARMS)))
        for alias in c.ARMS[:2]:
            same = dict(self.words,anchored=self.words[alias])
            plan = c.selection('anchored',self.scores,same)
            self.assertEqual((plan['anchored_alias'],plan['new_images'],plan['timed_arms']),(alias,0,list(c.ARMS[:2])))
        scores = dict(self.scores,matched={'fd520':99.,'fid120':500.})
        self.assertEqual(c.selection('matched',scores,self.words)['new_images'],0)
        with self.assertRaises(ValueError):
            c.selection('anchored',scores,self.words)

    def test_tie_break_is_on_fd520_only(self):
        tied = {a:dict(fd520=1.,fid120=100.-n) for n,a in enumerate(c.ARMS)}
        self.assertEqual(c.selection('stock',tied,self.words)['new_images'],0)
        with self.assertRaises(ValueError):
            c.selection('anchored',tied,self.words)

    def test_reused_timing_has_no_new_session(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder,parent = root/'new',root/'old'
            samples = {'stock':[.50]*10,'candidate':[.55]*10}
            c.freeze(folder/'quality.json',dict(run='train',new_images=0))
            c.freeze(parent/'confirm400/latency.json',dict(execution='source',seconds=samples,warmups=3))
            with patch.object(c,'PARENT',parent),patch.object(c,'FOLDER',folder),patch.object(c,'Deployment',side_effect=AssertionError):
                times = c.clock([],dict(new_images=0,donor_generation='source'),'train',replay=True)
                self.assertEqual(times,{'stock':.50,'matched':.55})
                self.assertEqual(c.read(folder/'clock.json')['new_calls'],0)

    def test_clock_order_balances_first_position_for_warmups_and_repeats(self):
        rows = [dict(id=str(i),seed=i) for i in range(13)]
        order = c.clock_order(rows)
        self.assertTrue(all(set(v) == set(c.ARMS) for v in order.values()))
        self.assertEqual([order[str(i)][0] for i in range(3)],list(c.ARMS))
        first = [order[str(i)][0] for i in range(3,13)]
        self.assertEqual(sorted(first.count(a) for a in c.ARMS),[3,3,4])

    def test_measured_selection_requires_both_improvements_and_latency(self):
        plan = dict(new_images=400)
        scores = dict(stock=80.,matched=79.5,anchored=79.)
        times = dict(stock=1.,matched=.98,anchored=1.05)
        self.assertTrue(c.eligible(plan,scores,times))
        self.assertFalse(c.eligible(plan,dict(scores,matched=79.),times))
        self.assertFalse(c.eligible(plan,dict(scores,stock=78.),times))
        self.assertFalse(c.eligible(plan,scores,dict(times,anchored=1.051)))
        self.assertFalse(c.eligible(dict(new_images=0),scores,times))

    def test_shared_delete_groups_recover_parent_contrast_and_physical_alias(self):
        from sana_offset_confirm import paired
        rng = np.random.default_rng(71)
        x,y,z = rng.normal(size=(3,400,6))
        labels = np.repeat(np.arange(10),40)
        old = paired(dict(stock=x,offset=y),z,labels)
        table = c.cfg.sample_scores(dict(stock=x,matched=y,anchored=y,reference=z),labels,c.ARMS)
        alias = c.cfg.contrast(table,{'anchored':1,'matched':-1})
        comp = c.cfg.contrast(table,{'matched':1,'stock':-1})
        np.testing.assert_allclose([comp['value'],*comp['t95'],*comp['deleted']],[old['delta'],*old['t95'],*old['deleted']],atol=1e-7)
        self.assertEqual(alias['value'],0)
        self.assertEqual(alias['t95'],[0,0])


if __name__ == '__main__':
    unittest.main()
