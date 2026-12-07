"""Post-hoc teacher-pair feature error versus real-image FID on two measured five-arm MJHQ panels."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

import pixart_scope_baselines400 as pix
import sana_joint400 as sana
from pixart_fid_cotangent import fid_cotangent
from pixart_last_step_paired2000 import groups,objhash
from search_fid_features import digest,fid_terms
from search_gains import record

ROOT=pix.ROOT
OUT=ROOT/'results/reports/bf16_feature_geometry400'
PIX_REPORT='bfc0d71537a5b0519f0fdd453f440fe8302440bf945b25113f6d57d988e5b302'
SANA_REPORT='79648dd41aa54a845c1689c8c25712aaea193429e1f9e0b81e8676d6716c3fc0'


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def same(a,b):
    require(np.isclose(a,b,rtol=1e-10,atol=1e-7),f'Archived or algebraic FID mismatch: {a}, {b}')


def check_rows(rows,directory,run,image_field,keys):
    files=[]
    for r in rows:
        p=directory/'rows'/(r['filename']+'.json')
        item=pix.read(p)
        require((item['id'],item['seed'],item['run'])==(r['id'],r['seed'],run) and set(keys)<=set(item[image_field]),'ID/seed/image receipt mismatch')
        files.append(digest(p))
    return objhash(files)


def pixart():
    out,p= pix.OUT,pix.PARENT
    rd=pix.read
    score=rd(out/'comparison.json'); end=rd(out/'completion.json')
    protocol=rd(out/'protocol.json')['design']; impl=rd(out/'implementation.json'); ex=rd(out/'execution.json')
    rows=rd(p/'manifest.json'); run=digest(out/'execution.json')
    require(digest(out/'comparison.json')==end['comparison_sha256']==PIX_REPORT and end['status']=='measured' and
            end['n']==score['n']==len(rows)==400 and score['run']==end['run']==run and score['protocol_sha256']==digest(out/'protocol.json')
            and end['implementation_sha256']==ex['implementation_sha256']==digest(out/'implementation.json') and
            all(digest(ROOT/k)==v for k,v in impl['source'].items()) and protocol['manifest_sha256']==digest(p/'manifest.json')
            and score['roles']==ex['roles']==protocol['role_to_arm'] and ex['weights']==protocol['weights']
            and score['parent_completion_sha256']==digest(p/'completion.json') and
            protocol['parent_run']==ex['parent_run']==digest(p/'execution.json') and protocol['parent_selection_sha256']==digest(p/'selection.json'),
            'Changed PixArt quality, cohort or physical roles')
    banks,proof=pix.parent_banks(protocol,rows)
    source_roles=['ordinary/'+a for a in ('svd32','fid','kid')]
    require(check_rows(rows,p,ex['parent_run'],'image_hashes',source_roles)==rd(p/'fid.json')['ordered_receipts_sha256'],
            'Wrong PixArt parent seeds')
    order=pix.orders(rows,list(pix.NEW),'scope_baselines/generate')
    receipts=check_rows(rows,out,run,'images',pix.NEW)
    require(receipts==score['ordered_receipts_sha256'] and objhash(order)==protocol['generation_order_sha256'] and
            all(pix.row_ready(r,order[r['id']],run) for r in rows),'Changed BF16 scope generation receipts')
    for a in pix.NEW:
        path=out/'features'/(a+'.npz')
        banks[a]=pix.verified_bank(path,rows,[pix.image_path(a,r) for r in rows],dict(protocol['scorer'],run=run,source=a,ordered_receipts_sha256=receipts))
        proof[a]=dict(path=str(path.relative_to(ROOT)),sha256=digest(path))
    require(proof==score['sources'] and set(banks)=={'reference','svd32','fid','kid','bf16','svd32_kv_bf16'}
            and score['group_sha256']==objhash(groups(rows).tolist()),'Missing PixArt bank or matched omission groups')
    return rows,banks,dict(report=PIX_REPORT,manifest=digest(p/'manifest.json'),features=proof,physical=ex['weights'],
                           group_sha256=score['group_sha256'],archived_fids=score['fid'])


def sana_model():
    rd=sana.read; out=sana.OUT
    score=rd(out/'confirmation.json'); end=rd(out/'completion.json'); sel=rd(out/'selection.json'); ex=rd(out/'execution.json')
    path=sana.scope.PARENT/'confirm400.json'; rows=rd(path); impl=rd(out/'implementation.json')
    require(end['status']=='measured' and score['n']==end['n']==len(rows)==400 and
            digest(out/'confirmation.json')==end['confirmation_sha256']==SANA_REPORT and end['run']==score['run']==digest(out/'execution.json')
            and end['selection_sha256']==score['selection_sha256']==ex['selection_sha256']==digest(out/'selection.json')
            and ex['implementation_sha256']==digest(out/'implementation.json') and
            all(digest(Path(sana.__file__).with_name(k))==v for k,v in impl['sources'].items()) and
            score['manifest_sha256']==sel['manifest_sha256']==digest(path) and sel['physical']==ex['physical'] and
            ex['ordered_rows_sha256']==sel['ordered_rows_sha256']==objhash(rows),'Changed SANA source or cohort')
    stats,proof,refs=sana.quality(rows,rd(sana.scope.OUT/'protocol.json'),sel)
    require(proof==score['sources'] and refs==score['reference_sources'] and set(proof)==set(sana.ROLES)
            and score['group_assignments_sha256']==objhash(groups(rows).tolist()),'Changed SANA source feature lineage')
    banks={}
    for a,src in proof.items():
        f=ROOT/src['feature']
        with np.load(f,allow_pickle=False) as data:
            provenance=json.loads(str(data['provenance']))
            receipts=check_rows(rows,f.parent.parent,src['run'],'images',[f.stem])
            require(receipts==provenance['ordered_receipts_sha256'] and data['ids'].tolist()==[r['id'] for r in rows],
                    'Wrong matched SANA seed/feature rows')
            banks[a]=data['features']
        same(stats['scores'][a]['fid'],score['scores'][a]['fid'])
    with np.load(ROOT/next(iter(refs)),allow_pickle=False) as data:
        banks['reference']=data['features']
    return rows,banks,dict(report=SANA_REPORT,manifest=digest(path),features=proof,real_sources=refs,
                           physical=ex['physical'],group_sha256=score['group_assignments_sha256'],
                           archived_fids={a:v['fid'] for a,v in score['scores'].items()})


def rank_info(x,r):
    a=(x-x.mean(0))/np.sqrt(len(x)-1)
    b=(r-r.mean(0))/np.sqrt(len(r)-1)
    s=np.linalg.svd(a@b.T,compute_uv=False)
    threshold=float(np.finfo(np.float64).eps*max(len(x),len(r),x.shape[1])*np.linalg.norm(a)*np.linalg.norm(b))
    kept=s[s>threshold]
    return dict(n=len(x),d=x.shape[1],max_centered_rank=min(len(x)-1,len(r)-1,x.shape[1]),cross_rank=len(kept),
                smallest_kept=float(kept.min()),largest=float(s[0]),cutoff=threshold)


def perms(rows):
    rng=np.random.default_rng(20261207)
    categories=np.asarray([r['category'] for r in rows])
    for _ in range(128):
        z=np.arange(len(rows))
        for c in sorted(set(categories.tolist())):
            ix=np.flatnonzero(categories==c)
            while True:
                other=rng.permutation(ix)
                if (ix!=other).all():
                    break
            z[ix]=other
        yield z


def interval(full,omitted):
    x=np.asarray(omitted)
    se=np.sqrt((len(x)-1)/len(x)*((x-x.mean())**2).sum())
    width=t.ppf(.975,len(x)-1)*se
    return dict(full=float(full),approximate_t95=[float(full-width),float(full+width)],omissions=x.tolist())


def analyze(rows,banks,base,optimized,source):
    reference=banks.pop('reference')
    require(all(x.shape==reference.shape==(400,2048) and x.dtype==np.float32 and np.isfinite(x).all() for x in [reference,*banks.values()]),'Invalid Inception features')
    y=reference.astype('float64'); x={k:v.astype('float64') for k,v in banks.items()}
    b=x['bf16']; v=x[base]; n,d=b.shape
    gf,gb=fid_cotangent(b,y); vf,gv=fid_cotangent(v,y)
    finite={}
    for name,origin,g,dir_,value in [('bf16',b,gb,v-b,gf),('svd32',v,gv,x[optimized[0]]-v,vf)]:
        h=1.e-5
        check=(fid_terms(origin+h*dir_,y)['fid']-fid_terms(origin-h*dir_,y)['fid'])/(2*h)
        linear=float(np.vdot(g,dir_))
        require(abs(check-linear)<1.e-4*max(1.,abs(linear)),'Cotangent disagrees with centered finite differences')
        finite[name]=dict(step=h,analytic=linear,numerical=check,fid=value,**rank_info(origin,y))
    groups0=groups(rows); shuffles=np.asarray(list(perms(rows))); scores={}; rowscores={}; deleted={}
    sh={}
    for a,z in x.items():
        m=((z-b)**2).mean(1); rowscores[a]=m
        rey=fid_terms(z,y); bf=fid_terms(z,b)
        same(rey['fid'],source['archived_fids'][a])
        linear=float(np.vdot(gb,z-b)); exact=rey['fid']-gf
        cost=(np.sum(z*z,axis=1)[:,None]+np.sum(b*b,axis=1)[None,:]-2*(z@b.T))/d
        vals=cost[np.arange(n)[None,:],shuffles].mean(1)
        sh[a]=vals
        require(np.allclose(m,cost.diagonal(),atol=1.e-13) and np.min(vals)>m.mean(),'Teacher pair permutation disagrees with direct MSE')
        q=shuffles[0]
        same(fid_terms(z,y)['fid'],fid_terms(z[q],y)['fid']); same(bf['fid'],fid_terms(z[q],b)['fid'])
        quarters=[]
        for j in range(10):
            keep=groups0!=j
            quarters.append(dict(mse=m[keep].mean(),real=fid_terms(z[keep],y[keep])['fid'],teacher=fid_terms(z[keep],b[keep])['fid']))
        deleted[a]=quarters
        scores[a]=dict(real_fid=rey['fid'],teacher_distribution_fid=bf['fid'],paired_bf16_mse=float(m.mean()),
             paired_by_row_mse=m.tolist(),unpaired_within_category_mse=dict(mean=float(vals.mean()),q025_q975=np.quantile(vals,[.025,.975]).tolist()),
             exact_from_bf16=exact,linear_from_bf16=linear,remainder_from_bf16=exact-linear,
             permuted_linear_from_bf16=float(np.vdot(gb,z[q]-b)))
    comparisons={}
    for a in x:
        if a==base:
            continue
        w=x[a]-v
        dm=rowscores[a]-rowscores[base]
        e=scores[a]['real_fid']-scores[base]['real_fid']
        f=scores[a]['teacher_distribution_fid']-scores[base]['teacher_distribution_fid']
        linear=float(np.vdot(gv,w))
        bf_linear=float(np.vdot(gb,w))
        absolute=sh[a]-sh[base]
        pseudo=np.array([np.vdot(gi,wi) for gi,wi in zip(gv,w,strict=True)])
        same(linear,float(pseudo.sum()))
        if np.std(dm)>0 and np.std(pseudo)>0:
            alignment=float(np.corrcoef(dm,pseudo)[0,1])
        else:
            alignment=None
        tmp={k:[p[k]-q[k] for p,q in zip(deleted[a],deleted[base],strict=True)] for k in ('mse','real','teacher')}
        comparisons[a]=dict(paired_bf16_mse_change=interval(dm.mean(),tmp['mse']),real_fid_change=interval(e,tmp['real']),
                bf16_distribution_fid_change=interval(f,tmp['teacher']),n_closer_to_bf16=int((dm<0).sum()),n_farther=int((dm>0).sum()),
                optimized=a in optimized,paired_decrease_and_fid_decrease=bool(dm.mean()<0 and e<0),
                same_direction_mse_and_real_fid=bool(np.sign(dm.mean())==np.sign(e)),
                category_shuffled_pair_mse_change_mean=float(absolute.mean()),category_shuffled_change_q025_q975=np.quantile(absolute,[.025,.975]).tolist(),
                linear_from_svd32=linear,remainder_from_svd32=e-linear,from_bf16_linear_contrast=bf_linear,
                from_bf16_remainder_contrast=e-bf_linear,row_mse_vs_svd32_directional_contribution_corr=alignment)
    return dict(n=n,feature_dim=d,source=source,cotangent=finite,scores=scores,comparisons_vs_svd32=comparisons,optimization_arms=optimized,
                group_ids=groups0.tolist(),row_ids=[r['id'] for r in rows],seed_sha256=objhash([r['seed'] for r in rows]))


if __name__=='__main__':
    results={}
    for label,loader,base,optimized in [('pixart',pixart,'svd32',['fid','kid']),('sana',sana_model,'baseline',['local_mse','image_fid'])]:
        panel,banks,source=loader()
        results[label]=analyze(panel,banks,base,optimized,source)
        print(label,[(a,round(z['paired_bf16_mse_change']['full'],6),round(z['real_fid_change']['full'],5)) for a,z in results[label]['comparisons_vs_svd32'].items()],flush=True)
    record(OUT/'diagnostic.json',dict(studies=results,script_sha256=digest(Path(__file__)),cotangent_sha256=digest(Path(__file__).with_name('pixart_fid_cotangent.py')),
                 fid_sha256=digest(ROOT/'scripts/search_fid_features.py'),shuffle='128 within-category derangements, same permutation across arms, no fixed pairs. Seed 20261207. FID invariance verified on first permutation. Intervals over shuffles are descriptive.',
                 limits='Post-hoc. Each point uses one seed and one ordinary native trajectory per prompt and model arm. The paired error includes trajectory differences from native repeat variability. Deletion intervals condition on the realization. The linear residual includes all higher-order terms for a finite feature displacement.'),
           immutable=True)
