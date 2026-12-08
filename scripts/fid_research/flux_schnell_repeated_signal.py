"""Estimate across-run feature and FID-label agreement for the same 128 physical endpoint pairs."""
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from fid_append_one import AppendOneFID
from pixart_poll_winner import store_result
from sana_mjhq_channel_optimizer import save_bank
from verify_deployment_table import gaussian_fid
from verify_flux_prompt_gain import ROOT, digest, read, require

FLUX=ROOT/'results/flux'
REPEATS=FLUX/'repeated_prompt_gain_fid_v1'
OLD=FLUX/'prompt_gain_transfer_v1'
ANCHOR=FLUX/'anchored_prompt_gain_fid_v1'
OUT=FLUX/'repeat_signal_fid_v1'
ARMS=('unit','challenger')


def reliability(first,second):
    a,b=np.array(first,np.float64),np.array(second,np.float64)
    require(a.shape==b.shape and a.ndim==1 and np.isfinite([a,b]).all(),'Invalid paired labels')
    u,v=a-a.mean(),b-b.mean()
    denom=u@u+v@v
    return dict(mean=[float(a.mean()),float(b.mean())],sd=[float(a.std(ddof=1)),float(b.std(ddof=1))],
                repeat_covariance=float(u@v/(len(a)-1)),
                relative_repeat_covariance=float(2*(u@v)/denom) if denom else None,
                spearman=float(spearmanr(a,b).statistic) if min(a.std(),b.std())>0 else None,
                sign_agreement=float(np.mean(np.sign(a)==np.sign(b))),
                half_difference_mean_square=float(np.square(a-b).mean()/2))


def feature_signal(first,second):
    delta=[d['challenger']-d['unit'] for d in (first,second)]
    lengths=[np.einsum('ij,ij->i',v,v) for v in delta]
    cross=np.einsum('ij,ij->i',*delta)
    denom=np.sqrt(lengths[0]*lengths[1])
    cos=np.divide(cross,denom,out=np.zeros_like(denom),where=denom>0)
    total=.5*(lengths[0]+lengths[1])
    return dict(cross=cross,total=total,cosine=cos,defined=denom>0,
                unit_repeat=np.linalg.norm(first['unit']-second['unit'],axis=1),
                high_repeat=np.linalg.norm(first['challenger']-second['challenger'],axis=1))


def run():
    OUT.mkdir(exist_ok=True)
    real_path=ROOT/'results/fid_protocol/real_fit2500/features.npz'
    signature=read(ANCHOR/'protocol.json')['files']
    archives=[OLD/'train_features.npz',ANCHOR/'background.npz',real_path]
    require(all(digest(p)==signature[str(p.relative_to(ROOT))] for p in archives),'Changed original background or reference')
    generation=read(REPEATS/'train_generation.json')
    fit=read(REPEATS/'selection.json')
    require(fit['generation']==digest(REPEATS/'train_generation.json') and
            read(OLD/'train_sources.json')['archive_sha256']==digest(archives[0]),'Wrong physical image banks')
    with np.load(archives[0],allow_pickle=False) as f:
        ids=f['ids'].tolist()
        original={a:f[a].astype(np.float64) for a in ARMS}
    fresh={}
    for a in ARMS:
        p=REPEATS/'train128/features'/(a+'.npz')
        require(digest(p)==generation['feature_sha256'][a],'Wrong repeat '+a)
        with np.load(p,allow_pickle=False) as f:
            require(f['ids'].tolist()==ids,'Different prompt order')
            fresh[a]=f['features'].astype(np.float64)
    rows=read(ROOT/'artifacts/data/search.json')
    require([r['id'] for r in rows]==ids and len(ids)==len(set(ids))==128,'Wrong training manifest')
    with np.load(archives[1],allow_pickle=False) as f:
        bg=f['features'].astype(np.float64)
        require(set(f['ids'].tolist()).isdisjoint(ids),'Overlapping background')
    with np.load(real_path,allow_pickle=False) as f:
        real=f['features'].astype(np.float64)
    op=AppendOneFID(bg,real)
    anchor_fit=read(ANCHOR/'selection.json')
    n=len(bg)+1
    data=feature_signal(original,fresh)
    checks=[]
    component_names=[]
    for k,d in zip(('prior','fresh'),(original,fresh),strict=True):
        step=d['challenger']-d['unit']
        endpoint=np.asarray(fit['methods'][k]['labels'])
        endpoint_mean=step@(d['unit'].mean(0)+d['challenger'].mean(0)-2*real.mean(0))
        scores={a:op.score(d[a]) for a in ARMS}
        anchored=n*(scores['challenger']-scores['unit'])
        if k=='prior':
            require(np.allclose(anchored,anchor_fit['labels'],atol=1e-6,rtol=0),'Changed previous append-one labels')
        else:
            for a,i in zip(ARMS,(0,len(ids)-1),strict=True):
                actual=gaussian_fid(np.vstack([bg,d[a][i]]),real)
                checks.append(abs(actual-scores[a][i]))
        # Difference of squared mean distances for the two possible appended rows.
        mean_u=(d['unit']-bg.mean(0))/n+(bg.mean(0)-real.mean(0))
        mean_h=(d['challenger']-bg.mean(0))/n+(bg.mean(0)-real.mean(0))
        anchored_mean=np.einsum('ij,ij->i',step,mean_u+mean_h)
        components=dict(endpoint=endpoint,endpoint_mean=endpoint_mean,endpoint_cov=endpoint-endpoint_mean,
                        anchored=anchored,anchored_mean=anchored_mean,anchored_cov=anchored-anchored_mean)
        component_names=list(components)
        data.update({k+'_'+name:v for name,v in components.items()})
    require(max(checks)<1e-8,'Direct SVD disagrees with anchored labels')
    labels={k:reliability(data['prior_'+k],data['fresh_'+k]) for k in component_names}
    require(abs(labels['endpoint']['spearman']-fit['paired_noise']['cost_spearman'])<1e-8,'Changed endpoint reliability')
    cats=np.array([r['category'] for r in rows])
    categories={k:np.flatnonzero(cats==k) for k in sorted(set(cats))}
    require(len(categories)==10,'Expected ten MJHQ categories')
    rng=np.random.default_rng(20261208)
    draws=[np.concatenate([rng.choice(ix,len(ix),replace=True) for ix in categories.values()]) for _ in range(2000)]
    def share(ix):
        return float(data['cross'][ix].mean()/data['total'][ix].mean())
    fp=dict(mean_cross_product=float(data['cross'].mean()),mean_delta_energy=float(data['total'].mean()),
            repeatable_energy_ratio=share(np.arange(len(ids))),
            category_stratified_row_percentiles=np.quantile([share(ix) for ix in draws],[.025,.975]).tolist(),
            median_within_prompt_cosine=float(np.median(data['cosine'][data['defined']])),
            positive_cosine_count=int(np.sum(data['cross']>0)),
            median_unit_repeat_l2=float(np.median(data['unit_repeat'])),median_high_repeat_l2=float(np.median(data['high_repeat'])))
    save_bank(OUT/'rows.npz',ids=np.array(ids),category=cats,**data)
    inputs=archives+[OLD/'train_sources.json',REPEATS/'train_generation.json',REPEATS/'selection.json',
                     ANCHOR/'selection.json',ANCHOR/'protocol.json',ROOT/'artifacts/data/search.json']
    store_result(OUT/'result.json',dict(inputs={str(p.relative_to(ROOT)):digest(p) for p in inputs},n=128,
                                        implementation=digest(Path(__file__)),rows=digest(OUT/'rows.npz'),feature_signal=fp,
                                        label_reliability=labels,max_svd_error=max(checks)))


if __name__=='__main__':
    run()
