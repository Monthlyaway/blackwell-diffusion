"""FID of adding each candidate image to a fixed empirical Gaussian feature bank."""
import numpy as np

from sana_budget_fid_math import _features


class AppendOneFID:
    """Reuse one SVD for all rank-one updates to the reference-weighted covariance."""
    def __init__(self, background, reference):
        x = _features(background,'Generated background')
        r = _features(reference,'Reference bank')
        if x.shape[1] != r.shape[1]:
            raise ValueError('Expected matching feature dimensions')
        self.new_count = len(x) + 1
        self.mean = x.mean(axis=0)
        target = r.mean(axis=0)
        self.mean_error = self.mean-target
        rc = (r-target)/np.sqrt(len(r)-1)
        xc = (x-self.mean)/np.sqrt(len(x))
        # R.T @ R is the unbiased reference covariance. Orthogonal factors
        # do not change the singular values defining the Bures cross trace.
        rfactor = np.linalg.qr(rc,mode='r')
        triangular = np.linalg.qr(xc @ rfactor.T,mode='r')
        full = triangular.shape[0] < triangular.shape[1]
        _, singular, vt = np.linalg.svd(triangular,full_matrices=full)
        self.eigenvalues = np.pad(singular**2,(0,len(vt)-len(singular)))
        self.basis = (rfactor.T @ vt.T)/np.sqrt(self.new_count)
        self.constant = float(self.mean_error@self.mean_error + np.vdot(xc,xc) + np.vdot(rc,rc) - 2*singular.sum())

    def score(self, candidates, *, quadrature_step=.25):
        x = np.asarray(candidates, dtype=np.float64)
        if (x.ndim!=2 or x.shape[1]!=len(self.mean) or not np.isfinite(x).all()
                or not .05<=quadrature_step<=.5):
            raise ValueError('Expected a finite row matrix and a supported integration step')
        d = x-self.mean
        coeff2 = (d @ self.basis)**2
        # tr(sqrt(A+uu.T))-tr(sqrt(A)) = integral log(1+u.T(A+s²I)^-1 u) ds/pi.
        # Integrate in log s; the two discarded tails vanish exponentially.
        log_s = np.arange(-48.,48.+quadrature_step/2,quadrature_step)
        s = np.exp(log_s)
        resolvent = 1/(self.eigenvalues[:,None] + s[None,:]**2)
        integrand = np.log1p(coeff2@resolvent) * s
        cross = np.trapezoid(integrand,x=log_s,axis=1)/np.pi
        m = self.new_count
        norm2 = np.einsum('ij,ij->i',d,d)
        return self.constant + (2*d@self.mean_error + norm2/m + norm2)/m - 2*cross
