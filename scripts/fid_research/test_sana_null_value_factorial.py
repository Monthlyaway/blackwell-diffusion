"""Independently check published factorial magnitudes and intervals using a covariance eigensolve."""
import unittest

import numpy as np
from scipy.stats import t
import torch

import sana_null_value_factorial as study

fid = study.fid


def covariance_terms(x, real, basis, scales):
    x = x.astype(np.float64)
    centered = x-x.mean(0)
    # In the eigenbasis of the nonzero real covariance, the Bures trace
    # is trace(sqrt(S V' C_gen V S)); no sample cross-Gram SVD is used.
    weighted = (centered @ basis.T) * scales / np.sqrt(len(x)-1)
    inside = weighted.T @ weighted
    cross = np.sqrt(np.maximum(np.linalg.eigvalsh(inside),0)).sum()
    mean = ((x.mean(0)-real.mean(0))**2).sum()
    cov = np.var(x,axis=0,ddof=1).sum()+np.var(real,axis=0,ddof=1).sum()-2*cross
    return np.array([mean+cov, mean, cov])


def elementary(s):
    base, null, pos, both = s
    dn0, dn1 = null-base,both-pos
    dp0, dp1 = pos-base,both-null
    return dict(null_at_positive_0=dn0,null_at_positive_1=dn1,positive_at_null_0=dp0,positive_at_null_1=dp1,
                null_marginal=(dn1+dn0)/2,positive_marginal=(dp1+dp0)/2,interaction=dp1-dp0,both_minus_parent=both-base)


class FactorialTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = fid.read(study.OUT/'results.json')

    def test_source_packed_bf16_residual_and_feature_norms(self):
        totals = {'features':np.zeros(4),'weights':np.zeros(4)}
        def extract(values):
            old,n,p,b = values
            return np.array([(v*v).sum() for v in (n-old,p-old,b-old,(b-p)-(n-old))])
        _,directions,features,_,_ = study.inputs()
        scores = self.archive
        for i,row_id in enumerate(scores['features']['prompts']):
            expected = extract([features[a][i].astype(np.float64) for a in fid.ROLES])
            actual = scores['features']['prompts'][row_id]['squared_norm']
            np.testing.assert_allclose(expected,list(actual.values()),rtol=2e-14,atol=1e-13)
            totals['features']+=expected
        banks = fid.weights(fid.fit.parent.load_proposals(),directions)
        for layer in fid.fit.NAMES:
            expected = extract([banks[a][layer].double().numpy() for a in fid.ROLES])
            np.testing.assert_allclose(expected,list(scores['weights']['layers'][layer]['squared_norm'].values()),
                                       rtol=2e-14,atol=1e-13)
            totals['weights']+=expected
        for key,norms in totals.items():
            np.testing.assert_allclose(norms,list(scores[key]['global_total']['squared_norm'].values()),
                                       rtol=2e-14,atol=1e-13)

    def test_all_confidence_intervals_via_independent_covariance_fid(self):
        folder=fid.OUT/'search128/features'
        src=fid.read(fid.OUT/'selection.json')['parent_source']['feature']
        files=[fid.ROOT/src,*[folder/(r+'.npz') for r in fid.ROLES[1:]]]
        with np.load(folder/'reference.npz',allow_pickle=False) as f:
            ref=f['features']
            ids=f['ids'].tolist()
        banks=[]
        for p in files:
            with np.load(p,allow_pickle=False) as f:
                self.assertEqual(f['ids'].tolist(),ids)
                banks.append(f['features'])
        result=self.archive
        labels=np.array([result['deletion']['id_to_group'][n] for n in ids])
        self.assertEqual(np.bincount(labels).tolist(),[16]*8)
        for cat in result['deletion']['categories'][0]:
            self.assertLessEqual(np.ptp([c[cat] for c in result['deletion']['categories']]),1)
        sets=[]
        for cut in [None,*range(study.GROUPS)]:
            keep=np.ones(len(ref),dtype=bool) if cut is None else labels!=cut
            real=ref[keep].astype(np.float64)
            _,singular,basis=np.linalg.svd((real-real.mean(0))/np.sqrt(len(real)-1),full_matrices=False)
            nonzero=singular>1e-10
            scores=[covariance_terms(x[keep],real,basis[nonzero],singular[nonzero]) for x in banks]
            if cut is None:
                for role,terms in zip(fid.ROLES,scores,strict=True):
                    np.testing.assert_allclose(terms,[result['fid128'][role][k] for k in study.TERMS],atol=1e-7,rtol=0)
            sets.append(elementary(scores))
        for effect,fields in result['contrasts'].items():
            center=sets[0][effect]
            cuts=np.array([d[effect] for d in sets[1:]])
            pseudo=8*center - 7*cuts
            width=t.ppf(.975,7)*pseudo.std(axis=0,ddof=1)/np.sqrt(8)
            for j,term in enumerate(study.TERMS):
                rec=fields[term]
                np.testing.assert_allclose(cuts[:,j],rec['delete_group'],atol=1e-7,rtol=0)
                np.testing.assert_allclose([center[j]-width[j],center[j]+width[j]],rec['t95'],atol=1e-7,rtol=0)

    def test_balanced_id_assignments_order_invariant(self):
        rows=fid.read(fid.panels.OUT/'search128.json')
        labels=study.balanced(rows)
        np.testing.assert_array_equal(study.balanced(rows[::-1])[::-1],labels)
        self.assertEqual(np.bincount(labels).tolist(),[16]*8)
        with self.assertRaises(ValueError):
            study.balanced(rows[:-1])


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
