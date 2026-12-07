"""Double-precision checks of paired KID's finite score and analytic origin feature VJP."""
import numpy as np
import torch

from benchmark_paired_objectives import PairedKID
from pixart_up_kid_fit import origin_cotangent


def main():
    rng = np.random.default_rng(64719)
    q, a, d = 8, 15, 2048
    b, ab, ar, v = [rng.normal(size=(n,d)) for n in (q,a,a,q)]
    ix = np.arange(q)
    def score(step):
        return PairedKID(b+step*v, b, ab, ar)(ix)
    cot = origin_cotangent(b, ab, ar)
    sampled_slope = (score(.001)-score(-.001))/.002
    contraction = float(np.sum(v*cot))
    np.testing.assert_allclose(contraction,sampled_slope,rtol=1e-6,atol=1e-9)

    # Implement unbiased cross terms independently as explicit differences
    # of feature-space kernels, including the exclusion of query diagonals.
    t, u, r = [torch.from_numpy(x) for x in (b,ab,ar)]
    def kernel(x, y):
        return (1+x@y.T/d)**3
    def explicit(c):
        witness = lambda x: (kernel(x,u)-kernel(x,r)).mean()
        quad = kernel(c,c) + kernel(t,t) - kernel(t,c) - kernel(c,t)
        return 2*(witness(c)-witness(t)) + quad[~torch.eye(q,dtype=torch.bool)].mean()
    query = t.clone().requires_grad_()
    g, = torch.autograd.grad(explicit(query),query)
    np.testing.assert_allclose(cot,g.numpy(),rtol=1e-9,atol=1e-12)
    np.testing.assert_allclose(score(.75),explicit(t+.75*torch.from_numpy(v)).item(),rtol=1e-9,atol=1e-14)
    print({"feature_dims":d, "max_gradient_abs_error":float(np.abs(cot-g.numpy()).max()),
           "finite_difference_abs_error":abs(contraction-sampled_slope)})


if __name__ == "__main__":
    main()
