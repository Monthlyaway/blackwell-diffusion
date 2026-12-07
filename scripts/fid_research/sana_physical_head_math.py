"""A rank-one steepest descent step in the physical BF16 output head's velocity metric."""
import numpy as np
import torch
from torch.nn.functional import linear


def check(ok,why):
    if not ok:
        raise ValueError(why)


def guided_head(output):
    check(output.shape==(2,1024,32),'Expected two CFG branches and 1024 ordered spatial tokens')
    # Match pipeline_sana: cast each branch to FP32 BEFORE combining and preserve both FP32 operations.
    raw=output.transpose(1,2).reshape(2,32,32,32).float()
    return (raw[0]+4.5*(raw[1]-raw[0])).unsqueeze(0)


def guided_hidden(hidden):
    h=hidden.detach().double().cpu().numpy()
    check(h.ndim==3 and h.shape[0]==2,'Wrong CFG hidden input')
    return h[0]+4.5*(h[1]-h[0])


def weight_vjp(velocity_gradient,hidden):
    g=velocity_gradient.detach().double().cpu()[0].flatten(1).numpy()
    x=guided_hidden(hidden)
    check(g.shape[1]==len(x),'Different velocity and hidden token layout')
    return g@x


def row_basis(weight):
    w=np.asarray(weight,dtype=np.float64)
    q,r=np.linalg.qr(w.T,mode='reduced')
    check(np.linalg.matrix_rank(r)==w.shape[0],'Public output head rows must be independent')
    return q*np.where(np.diag(r)<0,-1.,1.)


def inverse_root(cov):
    s,v=np.linalg.eigh((cov+cov.T)/2)
    tol=np.finfo(float).eps*len(s)*max(float(s[-1]),0.)
    check(s[0]>=-tol and s[-1]>0,'Invalid uncentered hidden second moment')
    good=s>tol
    return (v[:,good]/np.sqrt(s[good]))@v[:,good].T,s


def proposal(gradient,basis,cov,radius):
    """Minimize <G,delta> under rank one and RMS guided correction <=radius; no coefficient grid."""
    check(np.isfinite(gradient).all() and np.isfinite(radius) and radius>=0,'Invalid physical gradient or radius')
    root,eigenvalues=inverse_root(cov)
    g=(gradient@basis)@root
    u,s,vh=np.linalg.svd(g,full_matrices=False)
    if s[0]==0 or radius==0:
        return np.zeros_like(gradient),s,eigenvalues
    whitened=-np.sqrt(gradient.shape[0])*radius*np.outer(u[:,0],vh[0])
    return (whitened@root)@basis.T,s,eigenvalues


def cosine(a,b):
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.vdot(a,b)/den) if den>0 else None


def spectrum(a):
    # Output width is 32. Squared singular values of the full gradient can be found from its 32x32 Gram.
    v=np.linalg.eigvalsh(a@a.T).clip(0)[::-1]
    return dict(singular_values=np.sqrt(v).tolist(),top_fraction=float(v[0]/v.sum()) if v.sum()>0 else None)


class TerminalHead(torch.nn.Module):
    """Use resident stock weights on calls 1–19 and the physical alternate head on call 20."""
    def __init__(self,stock,alternate):
        super().__init__()
        self.stock,self.alternate=stock,alternate
        self.calls=0

    def forward(self,hidden):
        check(self.calls<20,'Unexpected additional SANA denoiser call')
        self.calls+=1
        return (self.alternate if self.calls==20 else self.stock)(hidden)
