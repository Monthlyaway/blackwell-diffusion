import unittest

import sana_blend_final5000 as final


def evidence(*, stock_wins=False, quality=-.1, latency=1.05):
    values = {'stock':5. if stock_wins else 7., 'minus_half':6.,'quarter':8.,'half':9.,'one':10.}
    choice = final.search.decisions({p:dict(values) for p in final.search.PASSES})
    roles = final.holdout.roles_for(choice['nonstock_alpha'])
    q = dict(native_selected=10.+quality,native_stock=10.,bf16_selected=9.,bf16_stock=9.5)
    d=q['native_selected']-q['native_stock']
    conf = {k:choice[k] for k in ('winner','nonstock','winner_alpha','nonstock_alpha')}
    conf.update(fids=q,roles={k:list(v) for k,v in roles.items()},
                native_winner_minus_stock={'value':0. if stock_wins else d},
                contrasts={'native_selected_minus_stock':{'value':d}},
                median_seconds=dict(native_stock=1.,native_selected=latency,bf16_stock=2.,bf16_selected=2.),
                timing_ratio={'native':latency})
    return choice,conf


class TerminalBlendEligibility(unittest.TestCase):
    def test_strict_quality_and_inclusive_latency(self):
        self.assertTrue(final.eligibility(*evidence())['promote'])
        for kwargs in (dict(quality=0),dict(quality=.1),dict(latency=1.050001)):
            self.assertFalse(final.eligibility(*evidence(**kwargs))['promote'])

    def test_nonzero_factorial_does_not_override_global_stock_winner(self):
        got=final.eligibility(*evidence(stock_wins=True))
        self.assertFalse(got['promote'])
        self.assertEqual((got['selected'],got['native_winner_minus_stock400'],got['native_winner_over_stock400']),
                         ('stock',0.,1.))

    def test_inconsistent_measurement_or_policy_rejected(self):
        for change in ({'nonstock_alpha':.5},{'native_winner_minus_stock':{'value':10.}}):
            choice,conf=evidence()
            conf.update(change)
            with self.assertRaises(ValueError):
                final.eligibility(choice,conf)


if __name__ == '__main__':
    unittest.main()
