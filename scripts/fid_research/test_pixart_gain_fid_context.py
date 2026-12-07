import unittest

import numpy as np
from scipy.linalg import eigvalsh, sqrtm

from pixart_gain_fid_context import PROBES, alignment, context_scores, selection


def direct_fid(generated, real):
    delta = generated.mean(0)-real.mean(0)
    c,d = np.cov(generated.T),np.cov(real.T)
    root = sqrtm(c)
    return float(delta@delta+np.trace(c)+np.trace(d)-2*np.sqrt(np.maximum(eigvalsh(root@d@root),0)).sum())


class ContextTest(unittest.TestCase):
    def test_only_active_rows_move_in_exact_fid_and_vjp(self):
        rng = np.random.default_rng(8601)
        center, prior, real = [rng.normal(size=(n,4)) for n in (9,15,65)]
        dk,dv = rng.normal(size=(2,9,4))
        h = 1.e-4
        probes = dict(zip(PROBES,(center-h*dk,center+h*dk,center-h*dv,center+h*dv),strict=True))
        for m in (0,5,15):
            result = context_scores(prior[:m],center,probes,real,h)
            expected = [direct_fid(np.vstack((prior[:m],probes[p])),real) for p in PROBES]
            np.testing.assert_allclose(list(result["endpoint_fid"].values()),expected,atol=1e-10)
            physical = (np.array(expected[1::2])-np.array(expected[::2]))/(2*h)
            np.testing.assert_allclose(result["physical_slope"],physical,atol=1e-9)
            np.testing.assert_allclose(result["projected_center_slope"],physical,atol=1e-7)
            np.testing.assert_allclose(result["rescaled_physical"],(m+len(center))/len(center)*physical,atol=1e-9)

    def test_zero_physical_displacement(self):
        rng = np.random.default_rng(300)
        x = rng.normal(size=(8,4))
        r = context_scores(x[:4],x,{p:x for p in PROBES},rng.normal(size=(22,4)),.125)
        self.assertEqual(r["projected_vs_physical"],{"cosine":None,"sign_agreement":[True,True]})
        self.assertEqual(r["physical_slope"],[0.,0.])
        self.assertEqual(alignment([1,0],[0,1]),{"cosine":0.,"sign_agreement":[False,False]})

    def test_order_is_balanced_nested_and_row_order_invariant(self):
        rows = [dict(id=f"{cat}{i}",category=cat) for cat in ("a","b","c") for i in range(4)]
        indices = selection(rows,"test")
        self.assertEqual(len(set(indices)),12)
        for rank in range(1,5):
            self.assertEqual(sorted([rows[i]["category"] for i in indices[:rank*3]]),sorted(["a","b","c"]*rank))
        reverse=rows[::-1]
        self.assertEqual([rows[i]["id"] for i in indices],[reverse[i]["id"] for i in selection(reverse,"test")])


if __name__=="__main__":
    unittest.main()
