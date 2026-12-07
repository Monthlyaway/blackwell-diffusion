"""Compare a frozen token-length decision to equally frequent switches within each category."""
import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import svdvals
import sana_token_policy as policy

N = 511
SEED = 631031
OUT = policy.OUT


def register():
    path=OUT/'permutation_plan.json'
    validation = OUT/'development400.json'
    if not validation.is_file():
        raise ValueError('This retrospective analysis requires the completed 400-image development evaluation')
    policy.record(path,dict(selection=policy.digest(OUT/'selection.json'),script=policy.digest(Path(__file__)),repeats=N,
            retrospective=True, development_result_available=policy.digest(validation),
            seed=SEED, target='Compare observed held-out FID400 with random assignment of the same two experts. '
            'Permute frozen route decisions only within MJHQ category, preserve the exact number of each per category. '
            'Use (1+number of randomized FIDs <= observed)/(1+repeats). This is descriptive under conditional exchangeability. '
            'Reuse actual paired native images and their features. No optimization on these permutations.'),immutable=True)


class RoutedFID:
    def __init__(self, x, y, r):
        n=len(r)
        self.n=n
        self.cross=[z @ ((r-r.mean(0))/(n-1)).T for z in (x,y)]
        self.norms=np.vstack([np.einsum('ij,ij->i',z,z) for z in (x,y)])
        self.diff=x-y
        self.sum_y=y.sum(0)
        self.mu_r=r.mean(0)
        self.tr_r=float(np.square(r-self.mu_r).sum()/(n-1))

    def __call__(self, mask):
        mu=(self.sum_y+self.diff[mask].sum(0))/self.n
        gram=np.where(mask[:,None],*self.cross)
        cross=svdvals(gram-gram.mean(axis=0),check_finite=False).sum()
        tr=(self.norms[0,mask].sum()+self.norms[1,~mask].sum()-self.n*np.dot(mu,mu))/(self.n-1)
        return float(np.square(mu-self.mu_r).sum()+tr+self.tr_r-2*cross)


def run():
    design=policy.read(OUT/'permutation_plan.json')
    observed=policy.read(OUT/'development400.json')
    endpoint=policy.read(policy.parent/'confirmation.json')
    rows=policy.read(policy.parent/'confirm400.json')
    counts=policy.lengths(rows,policy.read(policy.parent/'fid_implementation.json')['encoder_sha256'])
    mask=policy.policy_mask(policy.read(OUT/'selection.json')['rule'],counts)
    ids=[r['id'] for r in rows]
    bank=policy.comparison.matched
    src=observed['sources']
    mats=[bank(policy.trial.parent.ROOT/src[a]['feature'],src[a]['sha256'],ids) for a in ('five_fid','local')]
    real=bank(policy.parent/'confirm400/features/reference.npz',endpoint['feature_sha256']['reference'],ids)
    score=RoutedFID(*mats,real)
    observed_fid=score(mask)
    if (abs(observed_fid-observed['scores']['selected'])>1e-7 or
        any(abs(score(np.full(len(rows),m))-observed['scores'][a])>1e-7 for m,a in zip((True,False),policy.FIXED,strict=True)) or
        policy.objhash(mask.tolist())!=observed['mask_sha256'] or design['selection']!=policy.digest(OUT/'selection.json')):
        raise ValueError('Physical scores or assignments differ')
    cats=np.array([r['category'] for r in rows])
    buckets=[np.flatnonzero(cats==c) for c in np.unique(cats)]
    rng=np.random.default_rng(SEED)
    draws=[]
    for _ in range(N):
        m=mask.copy()
        for ix in buckets:
            m[ix]=rng.permutation(mask[ix])
        draws.append(score(m))
    q=(1+sum(d<=observed_fid for d in draws))/(1+len(draws))
    policy.record(OUT/'permutation400.json', dict(validation=policy.digest(OUT/'development400.json'),
        plan=policy.digest(OUT/'permutation_plan.json'),observed_fid=observed_fid,random_fids=draws,
        random_median=float(np.median(draws)),random_q025_q975=np.quantile(draws,[.025,.975]).tolist(),
        rank_fraction=q,category_key_counts={c:int(mask[cats==c].sum()) for c in np.unique(cats)}),immutable=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('register','run'))
    stage=cli.parse_args().stage
    register()
    if stage=='run':
        run()
