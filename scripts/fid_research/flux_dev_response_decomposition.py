"""Diagnose the reference dependence of physical FLUX-dev prompt FID replacement costs on two panels."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.stats import rankdata, spearmanr

from atomic_metadata import atomic_write_text
from flux_prompt_response import folds, replacement_costs, response
from sana_budget_fid_math import FixedReference
from verify_flux_prompt_gain import OUT as DONOR, ROOT, digest, open_bank, read, require


OUT=ROOT/'results/flux_dev/prompt_gain_geometry_v1'
REAL=ROOT/'results/fid_protocol/real_fit2500'
PANELS={'train':ROOT/'artifacts/data/search.json','holdout':ROOT/'results/flux_dev/pooled_fid_v1/new_fit128.json'}
REFS=('own128','other128','real2500')


def row_hash(rows):
    return sha256(json.dumps(rows,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def inputs(physical):
    # The donor's outcome must exist before looking at a held-out bank or route.
    end=read(DONOR/'outcome.json')
    fit=read(DONOR/'selection.json')
    route=read(DONOR/'holdout_routes.json')
    require(end['routes']==digest(DONOR/'holdout_routes.json') and end['selection']==route['selection']==digest(DONOR/'selection.json')
            and fit['protocol']==digest(DONOR/'protocol.json') and fit['winner']==end['winner']=='adaptive',
            'Changed upstream fit, route or outcome')
    proofs=[DONOR/n for n in ('outcome.json','selection.json','holdout_routes.json','protocol.json')]
    large_path=REAL/'features.npz'
    require(digest(large_path)==read(DONOR/'protocol.json')['plan']['real2500']==read(REAL/'real_fit2500.json')['sha256'],
            'Changed fixed reference archive')
    with np.load(large_path,allow_pickle=False) as f:
        large=f['features']; large_ids=f['ids'].tolist(); lp=json.loads(f['provenance'].item())
    require(len(set(large_ids))==len(large)==2500 and len(set(lp['image_hashes']))==2500 and
            lp['manifest_sha256']==digest(REAL/'manifest.json') and
            large_ids==[r['id'] for r in read(REAL/'manifest.json')],'Changed real2500 row identity')
    proofs.extend([large_path,REAL/'manifest.json',REAL/'real_fit2500.json'])
    panels={};identities={}
    identities['real2500']=(set(large_ids),set(lp['image_hashes']))
    counts={}
    for split in PANELS:
        signature=(fit if split=='train' else end)['sources']
        ids,bank=open_bank(split,signature)
        src=read(DONOR/(split+'_sources.json'))
        require(all(v.shape==(128,768 if k=='pooled_clip' else 2048) and np.isfinite(v).all() for k,v in bank.items()),
                'Wrong paired matrix')
        images=src['rows']
        identities[split]=(set(ids),{r['images']['reference']['image_sha256'] for r in images})
        require(len(identities[split][1])==128 and (split!='holdout' or ids==route['ids']),'Changed sample identity')
        if physical:
            rows=read(PANELS[split])
            require(row_hash(rows)==src['panel'] and ids==[r['id'] for r in rows],'Changed physical panel')
            for i,(r,item) in enumerate(zip(rows,images,strict=True)):
                require(r['seed']==item['seed'] and str((ROOT/item['images']['reference']['image']).resolve())==r['reference_image'],
                        'Changed seed or real reference path')
                for k,record in item['images'].items():
                    p=ROOT/record['image']
                    require(p.suffix==('.jpg' if k=='reference' else '.png') and digest(p)==record['image_sha256'],
                            'Physical image changed at '+str(p))
            for k,record in src['physical_feature_banks'].items():
                p=ROOT/record['path']
                require(digest(p)==record['sha256'],'Unbound parent feature archive')
                with np.load(p,allow_pickle=False) as f:
                    require(f['ids'].tolist()==ids and np.array_equal(bank[k],f['features']),'Different parent feature matrix')
            counts[split]=dict(native_png=256,real_jpeg=128)
        categories=np.asarray([Path(row['images']['reference']['image']).parent.name for row in images])
        if physical:
            require(categories.tolist()==[r['category'] for r in rows],'Different MJHQ categories')
        panels[split]=(ids,bank,categories)
        proofs.extend([DONOR/(split+'_sources.json'),DONOR/(split+'_features.npz')])
    overlaps={}
    for a,b in combinations(identities,2):
        pairs=[len(x&y) for x,y in zip(identities[a],identities[b],strict=True)]
        require(pairs==[0,0],'Real reference cohorts overlap')
        overlaps[a+'_vs_'+b]=dict(ids=pairs[0],jpeg_hashes=pairs[1])
    require(np.array_equal(folds(panels['train'][0]),fit['folds']),'Changed original OOF folds')
    return fit,route,end,panels,large,dict(files={str(p.relative_to(ROOT)):digest(p) for p in proofs},
        sample_overlap=overlaps,physical_file_hashes_checked=counts,scope='Exploratory, run after the outcome. No new fitting or generation.')


def terms_for_bank(x,ref):
    """Independent unsquared cross-factor SVD, including mean, total cov and its two terms."""
    x,r=np.asarray(x,dtype=np.float64),np.asarray(ref,dtype=np.float64)
    mx,mr=x.mean(0),r.mean(0)
    xc=(x-mx)/np.sqrt(len(x)-1); rc=(r-mr)/np.sqrt(len(r)-1)
    mean=float(np.square(mx-mr).sum())
    trace=float(np.vdot(xc,xc)+np.vdot(rc,rc))
    overlap=float(-2*np.linalg.svd(xc@rc.T,compute_uv=False).sum())
    return np.asarray([mean,trace+overlap,trace,overlap,mean+trace+overlap])


def labels(unit,high,ref):
    """n*(forward+reverse)/2 including exact quadratic mean and unbiased trace identities."""
    u,h=np.asarray(unit,dtype=np.float64),np.asarray(high,dtype=np.float64)
    n=len(u); idx=np.arange(n)
    require(n>1 and u.shape==h.shape and u.ndim==2 and len(ref)>1,'Need paired features and an independent covariance')
    paired=FixedReference(ref).bind(np.vstack((u,h)))
    total,fwd,rev=replacement_costs(paired,idx,idx+n)
    d=h-u
    mu,mh,mr=u.mean(0),h.mean(0),np.asarray(ref).mean(0,dtype=np.float64)
    mean=d@(mu+mh-2*mr)
    trace=(n/(n-1))*np.einsum('ij,ij->i',u+h-mu-mh,d)
    covariance=total-mean
    return dict(total=total,mean=mean,covariance=covariance,trace=trace,overlap=covariance-trace,
                forward=fwd,reverse=rev),paired


def direct_checks(u,h,r,lbl,idx):
    n=len(u)
    a,b=terms_for_bank(u,r),terms_for_bank(h,r)
    errors=[]
    for i in idx:
        ua,hb=u.copy(),h.copy()
        ua[i]=h[i];hb[i]=u[i]
        direct=n*.5*(terms_for_bank(ua,r)-a+b-terms_for_bank(hb,r))
        expected=np.asarray([lbl[k][i] for k in ('mean','covariance','trace','overlap','total')])
        errors.append(float(np.max(np.abs(direct-expected))))
    require(max(errors)<1e-6,'Independent SVD replacement decomposition differs')
    return dict(rows=list(map(int,idx)),max_error=max(errors))


def correlation(a,b):
    return float(spearmanr(a,b).statistic) if np.ptp(a)>0 and np.ptp(b)>0 else None


def comparison(a,b):
    return dict(sign_flips=int(np.count_nonzero((a<0)!=(b<0))),spearman=correlation(a,b),
                delta_mean=float(np.mean(b-a)),delta_sd=float(np.std(b-a,ddof=1)),mean_absolute_delta=float(np.mean(np.abs(b-a))))


def intercept_oof(unit,high,large,assign):
    n=len(unit); ix=np.arange(n); out=np.empty(n)
    bank=FixedReference(large).bind(np.vstack((unit,high)))
    for fold in range(4):
        train=ix[assign!=fold]
        y,_,_=replacement_costs(bank,train,train+n)
        out[assign==fold]=y.mean()
    return out


def stratified_permutations(categories,n_perm=4999):
    # Permute scores only across rows in the same MJHQ category, maintaining high/low counts per category.
    rng=np.random.default_rng(20261208)
    ix=np.tile(np.arange(len(categories)),(n_perm,1))
    for category in sorted(set(categories)):
        group=np.flatnonzero(categories==category)
        ix[:,group]=group[np.argsort(rng.random((n_perm,len(group))),axis=1)]
    return ix


def permutation_null(score,observed,perms):
    rank=rankdata(score); target=rankdata(observed)
    centered=rank-rank.mean(); y=target-target.mean()
    denom=np.linalg.norm(centered)*np.linalg.norm(y)
    observed_rho=float(centered@y/denom)
    rho=(centered[perms]@y)/denom
    true_score=float(np.mean((score<0)==(observed<0)))
    agreement=np.mean((score[perms]<0)==(observed<0),axis=1)
    return dict(n=len(perms),seed=20261208,conditional_on_category_and_fixed_labels=True,
                spearman_positive_tail=(1+int(np.count_nonzero(rho>=observed_rho-1e-12)))/(1+len(perms)),
                sign_accuracy_positive_tail=(1+int(np.count_nonzero(agreement>=true_score)))/(1+len(perms)),
                spearman_null_mean=float(rho.mean()),sign_accuracy_null_mean=float(agreement.mean()))


def label_summary(lbl,score,null,pair_d2,paired_jpeg,bank):
    n=len(score); ix=np.arange(n); y=lbl['total']
    def rule(s):
        mask=s<0
        calibrations={}
        for key,target in [('total',y),('mean',lbl['mean']),('covariance',lbl['covariance'])]:
            centered=s-s.mean()
            var=float(centered@centered)
            slope=float(centered@(target-target.mean())/var) if var>1e-18 else None
            r=float(np.corrcoef(s,target)[0,1]) if np.ptp(s)>0 and np.ptp(target)>0 else None
            calibrations[key]=dict(pearson=r,regression_slope=slope,intercept=float(target.mean()-slope*s.mean()) if slope is not None else None)
        return dict(prediction_mean=float(s.mean()),prediction_sd=float(s.std(ddof=1)),calibration=calibrations,
                    high=int(mask.sum()),agreement=float(np.mean(mask==(y<0))),
                    balanced_accuracy=float((np.mean(mask[y<0])+np.mean(~mask[y>=0]))/2) if 0<(y<0).sum()<n else None,
                    mse=float(np.square(y-s).mean()),spearman_total=correlation(s,y),
                    spearman_mean=correlation(s,lbl['mean']),spearman_covariance=correlation(s,lbl['covariance']),
                    fid=float(bank.fid(ix+mask*n)))
    terms={k:dict(mean=float(v.mean()),sd=float(v.std(ddof=1)),high_favored=int((v<0).sum()),
                  spearman_total=correlation(v,y)) for k,v in lbl.items() if k not in ('forward','reverse')}
    neg=float(np.mean(y<0))
    sign_mask=y<0
    return dict(terms=terms,clip=rule(score),training_intercept=rule(null),
                label_majority_accuracy=max(neg,1-neg),always_high_accuracy=neg,always_unit_accuracy=1-neg,
                hindsight_label_sign_fid=float(bank.fid(ix+sign_mask*n)),hindsight_label_high=int(sign_mask.sum()),
                unit_fid=bank.fid(ix),high_fid=bank.fid(ix+n),mean_covariance_sd_ratio=terms['mean']['sd']/terms['covariance']['sd'],
                mean_covariance_sample_cov=float(np.cov(lbl['mean'],lbl['covariance'])[0,1]),
                displacement=dict(squared_norm_vs_signed=correlation(pair_d2,y),squared_norm_vs_abs=correlation(pair_d2,np.abs(y)),
                      paired_jpeg_distance_delta_vs_signed=correlation(paired_jpeg,y),
                      paired_jpeg_distance_delta_vs_signed_agreement=float(np.mean((paired_jpeg<0)==(y<0)))))


def run(physical):
    fit,routes,outcome,data,large,provenance=inputs(physical)
    arrays={};result=dict(implementation=digest(Path(__file__)),sources=provenance,
        baseline='OOF intercept is the arithmetic mean of exact fixed-real2500 labels within each 96-row training fold. '
                 'Holdout intercept is the mean of all 128 frozen original labels. Both use zero threshold and ties choose unit.',
        panels={})
    for name,(ids,v,categories) in data.items():
        u,h=v['unit'],v['challenger']
        d=h.astype(float)-u
        disp=np.einsum('ij,ij->i',d,d)
        paired_dist=np.einsum('ij,ij->i',d,h.astype(float)+u.astype(float)-2*v['reference'].astype(float))
        if name=='train':
            pred=np.asarray(fit['oof_predicted_cost'])
            intercept=intercept_oof(u,h,large,folds(ids))
            require(int((pred<0).sum())==fit['oof_challenger_count'],'Unexpected OOF decisions')
        else:
            pred=response(v['pooled_clip'],fit['model'])
            intercept=np.full(len(u),np.mean(fit['symmetrized_cost']))
            require((pred<0).tolist()==routes['adaptive_challenger']==routes['selected_challenger'],'Wrong frozen prospective routes')
        other='holdout' if name=='train' else 'train'
        refs={'own128':v['reference'],'other128':data[other][1]['reference'],'real2500':large}
        arrays.update({name+'_'+k:a for k,a in [('ids',np.asarray(ids)),('categories',categories),('clip',pred),('intercept',intercept),
                    ('endpoint_d2',disp),('paired_jpeg_d2_change',paired_dist)]})
        folds_for_check=folds(ids)
        idx=[np.flatnonzero(folds_for_check==k)[0] for k in range(4)]
        panel=dict(reference={},reference_changes={},endpoint_d2_mean=float(np.mean(disp)));raw={}
        perms=stratified_permutations(categories) if name=='holdout' else None
        for key,ref in refs.items():
            labs,bank=labels(u,h,ref);raw[key]=labs
            stats=label_summary(labs,pred,intercept,disp,paired_dist,bank)
            if perms is not None:
                stats['null_test']=permutation_null(pred,labs['total'],perms)
            stats['svd_check']=direct_checks(u,h,ref,labs,idx)
            if name=='train' and key=='real2500':
                require(np.allclose(labs['total'],fit['symmetrized_cost'],atol=1e-7,rtol=0) and
                        abs(stats['clip']['fid']-fit['oof_scores']['adaptive'])<1e-7,'Original frozen training labels or score changed')
            if name=='holdout' and key in ('own128','real2500'):
                original=outcome['scores']['matched_real128' if key=='own128' else 'fixed_real2500']
                require(max(abs(stats[k]-original[src]) for k,src in [('unit_fid','unit'),('high_fid','challenger')])<1e-7 and
                        abs(stats['clip']['fid']-original['selected'])<1e-7, 'Original held-out image FID changed')
            panel['reference'][key]=stats
            arrays.update({f'{name}_{key}_{k}':val for k,val in labs.items()})
        for a,b in combinations(REFS,2):
            changes={k:comparison(raw[a][k],raw[b][k]) for k in ('total','mean','covariance')}
            require(np.array_equal(raw[a]['trace'],raw[b]['trace']),'Reference changed generated covariance trace')
            panel['reference_changes'][a+'_to_'+b]=changes
        result['panels'][name]=panel
    return arrays,result


def save(mode):
    physical=mode=='measure'
    out,stats=run(physical)
    p=OUT/'labels.npz'
    OUT.mkdir(parents=True,exist_ok=True)
    if physical and not p.exists():
        with NamedTemporaryFile(dir=OUT,delete=False) as f:
            np.savez_compressed(f,**out)
        Path(f.name).replace(p)
    with np.load(p,allow_pickle=False) as frozen:
        require(set(out)==set(frozen.files),'Different exported arrays')
        errors=[float(np.max(np.abs(a-frozen[k]))) for k,a in out.items() if a.dtype.kind=='f']
        require(max(errors)<1e-7 and all(np.array_equal(v,frozen[k]) for k,v in out.items() if v.dtype.kind!='f'),
                'Stored labels or ID arrays changed')
    stats['labels_sha256']=digest(p)
    path=OUT/'result.json'
    if physical:
        if path.exists():
            check=read(path)
            require(check['labels_sha256']==stats['labels_sha256'] and check['sources']==stats['sources'] and
                    check['implementation']==stats['implementation'],'Changed frozen study evidence')
        else:
            atomic_write_text(path,json.dumps(stats,indent=2,allow_nan=False)+'\n')
    else:
        old=read(path)
        require(stats['sources']['files']==old['sources']['files'] and old['implementation']==stats['implementation']
                and stats['labels_sha256']==old['labels_sha256'],'Different diagnostic source artifacts')
        def close(a,b):
            if isinstance(a,dict):
                return set(a)==set(b) and all(close(a[k],b[k]) for k in a)
            if isinstance(a,list):
                return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b,strict=True))
            if isinstance(a,float):
                return abs(a-b)<1e-7
            return a==b
        require(close(stats['panels'],old['panels']),'Reproduced statistics differ')
    print(mode,'verified',len(out),'arrays, maximum saved numerical difference',max(errors))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('measure','verify'))
    save(cli.parse_args().action)
