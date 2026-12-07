"""Use paired held-out random route draws to compare both frozen stochastic policies on their fit images."""
from pathlib import Path

import numpy as np

from flux_repeat_expected_fid_fit import (OUT, FixedReference, TwoRunFID, digest, ctx, mc_expected,
                                          prior, read, repeat, require, single)


def compare():
    one = read(single.OUT/'selection.json')
    two = read(OUT/'fit.json')
    ids, _, _, real, old_bank, _ = prior.training()
    rows, fresh = repeat.generate('train', False)
    require(ids == two['ids'] == one['ids'] == [r['id'] for r in rows], 'Different fit prompts')
    require(one['fullfit']['initial_probability'] == two['fullfit']['initial_probability'],
            'The fits have different initial probabilities')
    new_bank = FixedReference(real).bind(np.vstack([fresh['unit'], fresh['challenger']]))
    # mc_expected calls the two slots "initial" and "learned"; both inputs here are final fitted policies.
    probs = {key: np.asarray(fit['fullfit']['final_probability'])
             for key, fit in [('initial', one), ('learned', two)]}
    index = np.arange(len(ids))
    scores = {}
    for tag, bank in [('first', old_bank), ('second', new_bank), ('both', TwoRunFID(old_bank, new_bank))]:
        s = mc_expected(bank, index, index+len(ids), probs, prior.SEED+7, count=256)
        scores[tag] = dict(one_run=s['means']['initial'], two_run=s['means']['learned'],
                           delta=s['paired_delta'], paired_mc_se=s['paired_mc_se'])
    ctx.save(OUT/'stochastic_comparison.json', dict(fit=digest(OUT/'fit.json'),
             prior=digest(single.OUT/'selection.json'),implementation=digest(Path(__file__)),
             seed=prior.SEED+7,draws=256,reference_n=len(real),generated_n=len(ids),scores=scores))


if __name__=='__main__':
    compare()
