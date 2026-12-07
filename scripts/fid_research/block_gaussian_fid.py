"""Gaussian Fréchet distance using covariance blocks in a frozen PCA basis."""
import numpy as np
from scipy.linalg import eigh


def _samples(data):
    data = np.asarray(data)
    if data.ndim != 2 or len(data)<2 or not data.shape[1] or data.dtype.kind not in 'fiu' or not np.isfinite(data).all():
        raise ValueError('Requires finite real feature matrices with at least two rows')
    return data.astype(np.float64, copy=False)


def pooled_basis(b, r):
    """Descending eigenvectors (columns) of the equally weighted within-source sample covariances."""
    b, r = _samples(b), _samples(r)
    if b.shape[1] != r.shape[1]:
        raise ValueError('Anchor widths differ')
    bc, rc = b-b.mean(0), r-r.mean(0)
    cov = .5*((bc.T @ bc)/(len(b)-1)+(rc.T @ rc)/(len(r)-1))
    _, vec = eigh(cov,check_finite=False,driver='evd')
    basis = vec[:,::-1].copy()
    sign = np.sign(basis[np.abs(basis).argmax(axis=0), np.arange(basis.shape[1])])
    return basis*sign


class BlockFID:
    """Full mean loss plus block Bures distances. Score gradients use original coordinates."""
    def __init__(self, basis, reference, width=16):
        real = _samples(reference)
        self.basis = np.asarray(basis, dtype=np.float64)
        d = real.shape[1]
        if (self.basis.shape!=(d,d) or not np.isfinite(self.basis).all() or not isinstance(width,(int,np.integer))
                or width<1 or not np.allclose(self.basis.T@self.basis,np.eye(d),rtol=0,atol=1e-7)):
            raise ValueError('Expected an orthonormal full basis and positive integer block size')
        self.width = min(width,d)
        self.mean = real.mean(0)
        z = self.project(real)
        z -= z.mean(0)
        block = self._blocks(z)
        cov = block.transpose(0,2,1) @ block/(len(real)-1)
        self.real_trace = float(np.trace(cov,axis1=1,axis2=2).sum())
        # Work with the feature factor directly to avoid positive roundoff
        # eigenvalues of a singular covariance becoming spurious square roots.
        _,s,vh = np.linalg.svd(block/np.sqrt(len(real)-1),full_matrices=False)
        self.root = (vh.transpose(0,2,1)*s[:,None,:])@vh

    def project(self, x):
        x = _samples(x)
        if x.shape[1] != len(self.mean):
            raise ValueError('Feature width changed')
        return (x-self.mean) @ self.basis

    def _blocks(self, z):
        remainder = (-z.shape[1]) % self.width
        if remainder:
            z = np.pad(z, ((0,0),(0,remainder)))
        return z.reshape(len(z),-1,self.width).transpose(1,0,2)

    def _evaluate(self, z, gradient):
        z = _samples(z)
        if z.shape[1] != len(self.mean):
            raise ValueError('Projected feature width changed')
        mu = z.mean(0)
        centered = self._blocks(z-mu)
        factor = centered @ self.root/np.sqrt(len(z)-1)
        # The cross term is twice the nuclear norm of each factor. Thin SVD
        # avoids squaring its condition number when a block is rank deficient.
        if gradient:
            u, s, vh = np.linalg.svd(factor,full_matrices=False)
        else:
            s = np.linalg.svd(factor,compute_uv=False)
        trace = np.vdot(centered,centered)/(len(z)-1)
        value = float(mu@mu + trace+self.real_trace-2*s.sum())
        if not gradient:
            return value
        tolerance = np.finfo(float).eps * max(len(z),self.width) * s[:,:1]
        polar = (u*(s>tolerance)[:,None,:]) @ vh
        dz = 2*(centered/(len(z)-1) - polar @ self.root/np.sqrt(len(z)-1))
        dz = dz.transpose(1,0,2).reshape(len(z),-1)[:,:len(mu)]
        dz = dz-dz.mean(0)+2*mu/len(z)
        return value, dz @ self.basis.T

    def score_projected(self, z):
        """Score projected, real-mean-centered rows; permits reuse across query draws."""
        return self._evaluate(z,False)

    def score(self, x):
        return self.score_projected(self.project(x))

    def score_gradient(self, x):
        return self._evaluate(self.project(x),True)
