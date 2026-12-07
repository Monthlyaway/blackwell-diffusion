"""Paired Taylor terms of Gaussian FID at a regularized incumbent, with an independent target."""
import numpy as np
from scipy.linalg import eigh

from benchmark_paired_objectives import gaussian_influence


def matrix(rows, width=None):
    values=np.asarray(rows,dtype=np.float64)
    if values.ndim!=2 or len(values)<2 or (width is not None and values.shape[1]!=width) or not np.isfinite(values).all():
        raise ValueError('Expected at least two finite observations of the specified width')
    return values


class Transport:
    def __init__(self, baseline, reference, rank):
        b=matrix(baseline)
        r=matrix(reference,b.shape[1])
        self.base, self.target = b.mean(0), r.mean(0)
        cb,cr = np.atleast_2d(np.cov(b,rowvar=False)),np.atleast_2d(np.cov(r,rowvar=False))
        d=len(cb)
        if not isinstance(rank,(int,np.integer)) or not 1<=rank<=d:
            raise ValueError('Invalid projected covariance rank')
        self.ridge=(cb.trace()+cr.trace())/(4*d)
        if self.ridge<=0:
            raise ValueError('Regularization requires nonconstant anchors')
        cb.flat[::d+1]+=self.ridge
        cr.flat[::d+1]+=self.ridge
        w,v=eigh(cr,check_finite=False)
        root=(v*np.sqrt(w)) @ v.T
        s=root @ cb @ root
        eig,vec=eigh((s+s.T)*.5,check_finite=False)
        if eig[0]<=0:
            raise ArithmeticError('Regularized sandwich is not positive definite')
        rv=root @ vec
        self.transport=(rv/np.sqrt(eig)) @ rv.T
        self.transport=(self.transport+self.transport.T)*.5
        self.gradient=np.eye(d)-self.transport
        self.project=np.ascontiguousarray(rv[:,-rank:])
        self.trace_fraction=float(eig[-rank:].sum()/eig.sum())
        scales=np.sqrt(eig[-rank:])
        self.i,self.j=np.triu_indices(rank)
        a,b=scales[self.i],scales[self.j]
        multiplicity=np.where(self.i==self.j,.5,1.)
        self.factor=np.sqrt(multiplicity/(a*b*(a+b)))

    def paired(self, candidate, baseline):
        c=matrix(candidate,len(self.base)); b=matrix(baseline,len(self.base))
        if c.shape!=b.shape:
            raise ValueError('Mismatched paired candidate/baseline')
        linear=gaussian_influence(c,b,self.base,self.target,self.gradient)
        delta=c-b
        mean=(delta @ self.transport) @ delta.T
        u,v=(c-self.base) @ self.project,(b-self.base) @ self.project
        phi=(u[:,self.i]*u[:,self.j]-v[:,self.i]*v[:,self.j])*self.factor
        return PairedTerms(linear,mean,phi@phi.T)


class PairedTerms:
    def __init__(self, linear, mean, covariance):
        self.linear,self.mean,self.covariance=linear,mean,covariance
        # Keep diagonal-free cross-prompt contributions, including negative ones.
        np.fill_diagonal(self.mean,0.)
        np.fill_diagonal(self.covariance,0.)

    def __call__(self, indices):
        ix=np.asarray(indices)
        if ix.ndim!=1 or ix.dtype.kind not in 'iu' or len(ix)<2 or len(np.unique(ix))!=len(ix) or ix.min()<0 or ix.max()>=len(self.linear):
            raise ValueError('Use at least two distinct paired indices')
        n=len(ix)
        where=np.ix_(ix,ix)
        first=float(self.linear[ix].mean())
        mean=float(self.mean[where].sum()/(n*(n-1)))
        cov=float(self.covariance[where].sum()/(n*(n-1)))
        return dict(first=first,mean_cross=mean,covariance_cross=cov,second=first+mean+cov)
