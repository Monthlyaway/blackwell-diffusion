"""Audit a fixed four-band FID finite-difference optimizer from its archived terminal features."""
import argparse
from collections import Counter
import fcntl
from hashlib import sha256
import inspect
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, t

import sana_depth_search as search
from pixart_fid_cotangent import fid_cotangent
from pixart_last_step_paired2000 import groups
from search_fid_features import fid_terms
from search_gains import record

OUT=search.OUT/'gradient_audit'
TERMS=('fid','mean_squared_distance','covariance_distance')
STEPS=(1.e-4,1.e-5,1.e-6)
TINY=1.e-12
read,digest,objhash=search.read,search.digest,search.objhash


def require(ok,message):
    if not ok:
        raise ValueError(message)


def subsets(rows):
    require(len(rows)==160 and len({r['id'] for r in rows})==160 and sorted(Counter(r['category'] for r in rows).values())==[16]*10,
            'Line subsets require 160 unique, category-balanced prompts')
    categories=sorted({r['category'] for r in rows})
    result=[]
    for i in range(10):
        chosen=[]
        for c in categories:
            eligible=(j for j,r in enumerate(rows) if r['category']==c)
            chosen.extend(sorted(eligible,key=lambda j:sha256(f'sana-depth-gradient-audit/subset/{i}/{rows[j]["id"]}'.encode()).digest())[:10])
        result.append(sorted(chosen))
    require(len({tuple(u) for u in result})==10,'Repeated N=100 subset')
    return result


def register():
    fit_rows,line_rows,_,design=search.panel.load_panels()
    fold=groups(fit_rows)
    require(len(fit_rows)==100 and all(sorted(Counter(r['category'] for r,l in zip(fit_rows,fold,strict=True) if l==i).values())==[1]*10
                                       for i in range(10)), 'Unbalanced fit100 omissions')
    source=[Path(search.__file__),Path(inspect.getsourcefile(fid_cotangent)),Path(inspect.getsourcefile(fid_terms))]
    picks=subsets(line_rows)
    protocol=dict(search_design=digest(search.OUT/'design.json'),search_implementation=digest(search.OUT/'search_implementation.json'),
             fit_manifest=design['manifests'][0],line_manifest=design['manifests'][1],fit_rows=objhash(fit_rows),line_rows=objhash(line_rows),
             groups=fold.tolist(),subset_indices=picks,subset_ids_sha256=[objhash([line_rows[i]['id'] for i in sub]) for sub in picks],
             predeclared_functions_sha256=sha256((inspect.getsource(subsets)+inspect.getsource(register)).encode()).hexdigest(),
             sources={p.name:digest(p) for p in source},H=search.H.tolist(),h=search.RADIUS,feature_finite_difference_relative_steps=list(STEPS),
             fit='Use the archived stable-down native FID100 banks. Each Hadamard slope is (Fplus−Fminus)/(2h); each band gradient is H.T @ slope / 4. Decompose the secant, anchor-cotangent contraction and unscaled second difference into mean and covariance FID.',
             rank='Cross Gram M=AB.T for centered and 1/sqrt(n-1) scaled banks. Use the support polar factor from fid_cotangent. Report numerical rank and structural ceiling. For feature direction Z report the nuclear norm of the double-null-space projection of dM. Right and left derivatives are contraction minus and plus twice that norm.',
             numerical='Symmetric and one-sided feature-space probes at step sizes times ||X-mean(X)||_F / ||Z||_F (floored anchor norm at 1). Report numerical discrepancies without changing the fitted point.',
             uncertainty='Ten category-balanced deletion groups, one prompt per category omitted each time. Recompute exact FIDs and cotangent, band gradients and directional curvature in each deletion. T(9) jackknife spread about full estimate; cosine and component sign agreement conditional on fixed seeds.',
             line='Compare g100 dot physical-candidate coordinate displacement with measured FID160 delta from its own anchor. Repeat all scores and rankings on the frozen ten category-balanced size100 subsets. Signed and ranked agreement uses distinct physical arms; record all logical aliases and their coordinate predictions. Overlapping subsets are correlated sensitivity checks.',
             sign_threshold=TINY,scope='CPU feature analysis only. No new candidate, image or confirmation score. Weight-space perturbations are measured as finite secants, with no assumption that native discrete image generation is differentiable.')
    path=OUT/'protocol.json'
    if not path.exists():
        require(not (search.OUT/'fit100/execution.json').exists() and not (search.OUT/'fit_selection.json').exists(),'Fit100 already started before audit registration')
    record(path,protocol,immutable=True)
    return fit_rows,line_rows,protocol


def centered(x):
    shifted=np.asarray(x,dtype=np.float64)-x[0]
    return (shifted-shifted.mean(0))/np.sqrt(len(x)-1)


def geometry(x,y):
    x,y=np.asarray(x,dtype=np.float64),np.asarray(y,dtype=np.float64)
    fid,cot=fid_cotangent(x,y)
    a,b=centered(x),centered(y)
    u,s,vh=np.linalg.svd(a@b.T,full_matrices=True)
    cutoff=np.finfo(np.float64).eps*max(len(x),len(y),x.shape[1])*np.linalg.norm(a)*np.linalg.norm(b)
    rank=int(np.count_nonzero(s>cutoff))
    max_rank=min(len(x)-1,len(y)-1,x.shape[1])
    require(rank<=max_rank and np.isclose(fid,fid_terms(x,y)['fid'],atol=1.e-8), 'Cross-Gram or analytic anchor FID mismatch')
    mean=(2./len(x))*(x.mean(0)-y.mean(0))
    return dict(cot=cot,mean=mean,y_center=b,left_null=u[:,rank:],right_null=vh[rank:].T,
                rank=dict(rank=rank,structural_ceiling=max_rank,rank_below_ceiling=rank<max_rank,
                          cutoff=float(cutoff),smallest_supported=float(s[rank-1]) if rank else None,
                          largest_discarded=float(s[rank]) if rank<len(s) else None))


def contraction(x,y,z,g,check):
    total=float(np.vdot(g['cot'],z))
    mean=float(z.sum(0)@g['mean'])
    cross_direction=centered(z)@g['y_center'].T
    projected=g['left_null'].T@cross_direction@g['right_null']
    cusp=float(np.linalg.svd(projected,compute_uv=False).sum())
    right,left=total-2*cusp,total+2*cusp
    out=dict(cotangent=dict(fid=total,mean_squared_distance=mean,covariance_distance=total-mean),
             null_direction_nuclear_norm=cusp,right_derivative=right,left_derivative=left)
    if check:
        norm=float(np.linalg.norm(z))
        value=fid_terms(x,y)['fid']
        checks=[]
        for fraction in STEPS:
            step=fraction*max(1.,float(np.linalg.norm(x-x.mean(0))))/norm if norm else fraction
            hi=fid_terms(x+step*z,y)['fid']
            lo=fid_terms(x-step*z,y)['fid']
            symmetric=(hi-lo)/(2*step)
            checks.append(dict(relative_step=fraction,scalar_step=step,central=symmetric,central_error=symmetric-total,
                               right=(hi-value)/step,right_error=(hi-value)/step-right,
                               left=(value-lo)/step,left_error=(value-lo)/step-left))
        out['continuous_steps']=checks
    return out


def fit_estimate(banks,real,check=False):
    roles=set(search.fit_points([0.]*5))
    require(set(banks)==roles and all(a.shape==real.shape for a in banks.values()),'Incomplete Hadamard arms or rows')
    x=np.asarray(banks['anchor'],dtype=np.float64)
    values={k:fid_terms(v,real) for k,v in banks.items()}
    geom=geometry(x,real)
    rows=[]
    for i in range(4):
        p,m=(f'h{i}_{s}' for s in ('plus','minus'))
        z=(np.asarray(banks[p],dtype=np.float64)-banks[m])/(2*search.RADIUS)
        secant={k:(values[p][k]-values[m][k])/(2*search.RADIUS) for k in TERMS}
        curve={k:values[p][k]+values[m][k]-2*values['anchor'][k] for k in TERMS}
        result=contraction(x,real,z,geom,check)
        require(np.isclose(secant['fid'],secant['mean_squared_distance']+secant['covariance_distance'],atol=1e-8)
                and np.isclose(curve['fid'],curve['mean_squared_distance']+curve['covariance_distance'],atol=1e-8),
                'Mean/covariance slope or curvature does not reconstruct FID')
        rows.append(dict(direction=search.H[i].tolist(),scalar_slope=secant,curvature=curve,
                         second_difference_over_h2={k:v/search.RADIUS**2 for k,v in curve.items()},**result))
    gradients={}
    for kind in ('scalar_slope','cotangent'):
        gradients[kind]={k:(search.H.T@np.array([r[kind][k] for r in rows])/4).tolist() for k in TERMS}
    return dict(scores=values,gram=geom['rank'],hadamard=rows,band_gradient=gradients)


def uncertainty(full,deleted):
    full=np.asarray(full,float)
    d=np.asarray(deleted,float)
    require(d.shape==(10,*full.shape),'Expected ten aligned omitted estimates')
    se=np.sqrt(.9*np.square(d-d.mean(0)).sum(0))
    margin=t.ppf(.975,9)*se
    return dict(full=full.tolist(),delete_group_se=se.tolist(),approximate_t95=np.stack([full-margin,full+margin],axis=-1).tolist(),
                deletion_sign_matches=(sign(d)==sign(full)).sum(0).tolist())


def sign(x):
    x=np.asarray(x)
    return np.where(abs(x)<=TINY,0,np.sign(x))


def direction_agreement(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    norm=float(np.linalg.norm(a)*np.linalg.norm(b))
    return dict(cosine=float(np.vdot(a,b)/norm) if norm else None,sign_matches=int((sign(a)==sign(b)).sum()),
                n=len(a),l2_gap=float(np.linalg.norm(a-b)))


def fit_audit(banks,real,labels):
    full=fit_estimate(banks,real,check=True)
    require(Counter(labels.tolist())=={i:len(real)//10 for i in range(10)},'Unbalanced paired deletions')
    deleted=[fit_estimate({k:v[labels!=j] for k,v in banks.items()},real[labels!=j]) for j in range(10)]
    uncertain={}
    for kind in ('scalar_slope','cotangent'):
        uncertain[kind]={k:uncertainty(full['band_gradient'][kind][k],[d['band_gradient'][kind][k] for d in deleted]) for k in TERMS}
    for kind in ('scalar_slope','cotangent','curvature'):
        uncertain['hadamard_'+kind]={k:uncertainty([r[kind][k] for r in full['hadamard']],
            [[r[kind][k] for r in d['hadamard']] for d in deleted]) for k in TERMS}
    g=full['band_gradient']['scalar_slope']['fid']
    return dict(full=full,deleted=deleted,sensitivity=uncertain,
                scalar_vs_cotangent=direction_agreement(g,full['band_gradient']['cotangent']['fid']),
                deletion_stability=[direction_agreement(g,d['band_gradient']['scalar_slope']['fid']) for d in deleted])


def comparison(pred,actual,arms):
    p=np.array([pred[a] for a in arms])
    y=np.array([actual[a] for a in arms])
    corr=spearmanr(p,y).statistic if len(arms)>1 and len(set(p))>1 and len(set(y))>1 else None
    non_anchor=[i for i,a in enumerate(arms) if a!='anchor']
    same=0
    total=0
    for i in range(len(arms)):
        for j in range(i):
            same+=int(sign(p[i]-p[j])==sign(y[i]-y[j]))
            total+=1
    return dict(distinct_physical_arms=list(arms),spearman=float(corr) if corr is not None else None,
                signed_improvement_matches=int((sign(p[non_anchor])==sign(y[non_anchor])).sum()),non_anchor=len(non_anchor),
                pair_order_matches=same,pair_count=total,rmse=float(np.sqrt(np.mean((p-y)**2))))


def line_audit(banks,real,points,aliases,gradient,picks):
    require(set(points)==set(aliases)==set(banks) and aliases['anchor']=='anchor' and len(gradient)==4,'Invalid fixed line arm labels')
    canonical=list(dict.fromkeys(aliases.values()))
    require(all(a in canonical and aliases[a]==a for a in canonical),'Invalid physical representatives')
    anchor=np.asarray(points['anchor'])
    pred={}
    for name,q in points.items():
        q=np.asarray(q)
        require(q.shape==anchor.shape==(5,) and q[4]==anchor[4],'Line search changed fixed V')
        pred[name]=float((q[:4]-anchor[:4])@gradient)
    def at(rows):
        fids={a:fid_terms(banks[a][rows],real[rows])['fid'] for a in canonical}
        actual={a:fids[aliases[a]]-fids['anchor'] for a in points}
        return dict(n=len(real[rows]),fids={a:fids[aliases[a]] for a in points},actual_delta=actual,
                    prediction_error={a:pred[a]-v for a,v in actual.items()}, agreement=comparison(pred,actual,canonical))
    full=at(slice(None))
    part=[at(np.asarray(s,dtype=int)) for s in picks]
    for sub in part:
        sub['full160_vs_subset100']=comparison(full['actual_delta'],sub['actual_delta'],canonical)
    return dict(predicted_delta=pred,full=full,subsets=part,distinct_physical=len(canonical),
                subset_delta_ranges={a:np.quantile([v['actual_delta'][a] for v in part],[0,.5,1]).tolist() for a in points},
                subset_sign_agreement_by_point={a:int(sum(sign(v['actual_delta'][a])==sign(pred[a]) for v in part)) for a in points},
                subset_overlap_counts=[[len(set(x)&set(y)) for y in picks] for x in picks])


def source_banks(stage,rows,protocol):
    from PIL import Image
    root=search.OUT
    is_fit=stage=='fit'
    index=0 if is_fit else 1
    folder=root/('fit100' if is_fit else 'line160')
    selection_file=root/(stage+'_selection.json')
    sel=read(selection_file)
    old=read(root/'initialization.json')
    parent_receipt=root/('initialization.json' if is_fit else 'fit_selection.json')
    points=search.fit_points(old['anchor']) if is_fit else search.line_points(old['anchor'],read(parent_receipt)['directions'])
    impl=read(root/'search_implementation.json')
    parent_impl=read(search.PARENT/'fid_implementation.json')
    require(digest(root/'search_implementation.json')==protocol['search_implementation']
            and impl['design_sha256']==protocol['search_design'] and all(digest(search.parent.ROOT/k)==v for k,v in impl['sources'].items())
            and impl['parent_implementation']==digest(search.PARENT/'fid_implementation.json') and
            impl['proposals_sha256']==digest(search.PARENT/'proposals.safetensors'),'Changed frozen SANA study or software')
    proposals=search.weights.load_proposals()
    phys,aliases,unique=search.identities(points,proposals)
    ex=read(folder/'execution.json')
    run=digest(folder/'execution.json')
    require(sel['n']==len(rows) and sel['parent_sha256']==ex['parent_sha256']==digest(parent_receipt)
            and sel['points']==ex['points']==points and sel['aliases']==ex['aliases']==aliases and
            sel['physical']==ex['physical_sha256']==phys and unique==ex['arms'] and ex['fixed_down'] and ex['triton']=='3.4.0'
            and '5090' in ex['gpu'] and ex['scorer']==parent_impl['scorer']==search.parent.policy() and
            ex['stage']==folder.name and ex['implementation_sha256']==protocol['search_implementation']
            and ex['manifest_sha256']==protocol[stage+'_manifest'] and ex['ordered_rows_sha256']==objhash(rows)==protocol[stage+'_rows']
            and ex['references_sha256']==impl['references'][index]==objhash([digest(Path(r['reference_image'])) for r in rows])
            and ex['embeddings_sha256']==objhash([digest(search.parent.ROOT/'artifacts/embeddings/sana'/(search.parent.encoder_cache_key(r)+'.pt')) for r in rows])
            and ex['lowrank_layout_sha256']==impl['layout'] and ex['generation_matmul_tf32'] is False and ex['generation_cudnn_tf32'] is True,
            'Mismatched source weights, generation, captions, scorer or panel')
    repeat=folder/'anchor_repeat/repeat.json'
    repeat_files=[repeat.parent/(s+'.png') for s in ('first','duplicate')]
    expect=dict(run=run,id=rows[0]['id'],seed=rows[0]['seed'],size=[1024,1024],bit_exact=True,png_sha256=[digest(p) for p in repeat_files])
    require(read(repeat)==expect and sel['repeat_sha256']==digest(repeat),'Changed stability witness')
    pixels=[]
    for p in [*repeat_files,folder/'images/anchor'/(rows[0]['filename']+'.png')]:
        with Image.open(p) as im:
            require(im.mode=='RGB' and im.size==(1024,1024),'Invalid stability image')
            pixels.append(np.asarray(im))
    require(all(np.array_equal(pixels[0],v) for v in pixels[1:]),'Stable mode did not reproduce the anchor')
    data,proof=search.parent.measure(folder,rows,unique,run,parent_impl['scorer'],None)
    require(search.previous.same_report(sel['evidence'],proof) and set(sel['fids'])==set(aliases)
            and all(np.isclose(sel['fids'][a],proof['scores'][b]['fid'],rtol=1e-10,atol=1e-7) for a,b in aliases.items())
            and sel['images']==len(unique)*len(rows)+2, 'Changed source images, features, scores or aliases')
    return {a:data[b] for a,b in aliases.items()},data['reference'],sel,dict(selection_sha256=digest(selection_file),run=run,
        feature_sha256=proof['feature_sha256'],ordered_receipts_sha256=proof['ordered_receipts_sha256'],repeat_sha256=digest(repeat),
        distinct_physical=len(unique),logical_candidates=len(points),scored_images=len(rows)*len(unique),repeat_images=2,
        points=points,physical=phys,aliases=aliases,source_order_sha256=proof['order_sha256'])


def compatible(a,b):
    if isinstance(a,dict):
        return isinstance(b,dict) and set(a)==set(b) and all(compatible(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return isinstance(b,list) and len(a)==len(b) and all(compatible(i,j) for i,j in zip(a,b,strict=True))
    if isinstance(a,float):
        return isinstance(b,(float,int)) and np.isclose(a,b,atol=1e-7,rtol=1e-9)
    return a==b


def publish(path,content):
    if path.is_file():
        require(compatible(content,read(path)), 'Frozen audit result did not reproduce: '+path.name)
    else:
        record(path,content,immutable=True)
    return read(path)


def formatted(values):
    return ', '.join(f'{v:+.5f}' for v in values)


def markdown(fit,line=None):
    from atomic_metadata import atomic_write_text
    f=fit['full']
    g=f['band_gradient']['scalar_slope']['fid']
    geom=f['gram']
    a=fit['scalar_vs_cotangent']
    text=['# SANA four-band FID gradient audit','',
          f"FID100 used {fit['source']['distinct_physical']} distinct native packed weights on 100 paired prompts. "
          f"The centered cross-Gram rank was {geom['rank']}/{geom['structural_ceiling']}.",
          '', 'The scalar finite-difference band gradient in block order 0–4, 5–9, 10–14, 15–19 was '+formatted(g)+'.',
          'The corresponding feature-cotangent projection was '+formatted(f['band_gradient']['cotangent']['fid'])+'.',
          f"The cosine between the two four-vectors was {a['cosine'] if a['cosine'] is not None else 'undefined'}; "
          f"{a['sign_matches']}/4 components agreed in sign.",
          '', '| Hadamard row | Scalar slope | Cotangent slope | Mean contribution to scalar slope | Covariance contribution | F+ + F− − 2F0 |',
          '|---|---:|---:|---:|---:|---:|']
    for i,d in enumerate(f['hadamard']):
        p=d['scalar_slope']
        text.append(f"| {i+1} | {p['fid']:+.5f} | {d['cotangent']['fid']:+.5f} | {p['mean_squared_distance']:+.5f} | {p['covariance_distance']:+.5f} | {d['curvature']['fid']:+.5f} |")
    intervals=fit['sensitivity']['scalar_slope']['fid']
    text.extend(['','The ten paired deletions each remove one example from every category. The approximate t(9) intervals for the four gradient coordinates are '+
                 ', '.join(f'[{lo:+.4f}, {hi:+.4f}]' for lo,hi in intervals['approximate_t95'])+'.',
                 'Deletion sign agreements with the full gradient are '+', '.join(f'{k}/10' for k in intervals['deletion_sign_matches'])+'.',
                 '', 'The largest central feature-space derivative error at the smallest step was '+
                 f"{max(abs(r['continuous_steps'][-1]['central_error']) for r in f['hadamard']):.3g}. "+
                 'The largest directional null-space nuclear norm was '+f"{max(r['null_direction_nuclear_norm'] for r in f['hadamard']):.3g}."+
                 ' The archive includes one-sided derivative checks at all three step sizes.'])
    if line:
        text.extend(['','## Transfer to the fixed line search','',
                     f"{line['source']['distinct_physical']} distinct packed checkpoints were scored on 160 independent line-search prompts. "
                     'All deltas below use the line panel’s own anchor. The subset range spans ten overlapping, predeclared category-balanced samples of 100.',
                     '', '| FID160 arm | Predicted ΔFID | Measured ΔFID160 | Measured ΔFID100 subset range | Sign agreements across subsets |',
                     '|---|---:|---:|---:|---:|'])
        for k,v in line['predicted_delta'].items():
            lo,_,hi=line['subset_delta_ranges'][k]
            text.append(f"| {k} | {v:+.5f} | {line['full']['actual_delta'][k]:+.5f} | [{lo:+.5f}, {hi:+.5f}] | {line['subset_sign_agreement_by_point'][k]}/10 |")
        full=line['full']['agreement']
        text.extend(['',f"Across distinct packed arms, {full['pair_order_matches']}/{full['pair_count']} pair orderings agreed and "
                     f"{full['signed_improvement_matches']}/{full['non_anchor']} anchor-relative signs agreed. "
                     'The subset analyses document sensitivity to panel size and composition; their overlapping samples do not furnish independent replications.'])
    else:
        text.extend(['','The frozen FID160 line measurement is pending.'])
    text.extend(['','These are CPU analyses of generated-image FID on the stable-down search path, conditional on the generation seeds. '
                 'The independent ordinary-kernel FID400 is excluded from this audit.',''])
    atomic_write_text(OUT/'report.md','\n'.join(text))


def execute(stage):
    fit_rows,line_rows,protocol=register()
    if stage=='prepare':
        return
    inputs,reference,selection,proof=source_banks('fit',fit_rows,protocol)
    result=fit_audit(inputs,reference,np.asarray(protocol['groups']))
    require(np.allclose(result['full']['band_gradient']['scalar_slope']['fid'],selection['gradient'],rtol=1e-9,atol=1e-7),
            'Measured scalar gradient differs from the frozen optimizer')
    bindings=dict(protocol_sha256=digest(OUT/'protocol.json'),implementation_sha256=digest(Path(__file__).resolve()))
    fit=publish(OUT/'fit.json',dict(**bindings,source=proof,**result))
    if stage=='fit':
        markdown(fit, read(OUT/'line.json') if (OUT/'line.json').is_file() else None)
        return
    banks,reference,selection,proof=source_banks('line',line_rows,protocol)
    g=fit['full']['band_gradient']['scalar_slope']['fid']
    audit=line_audit(banks,reference,selection['points'],selection['aliases'],g,protocol['subset_indices'])
    require(all(np.isclose(v,selection['fids'][k],atol=1.e-7,rtol=1.e-10) for k,v in audit['full']['fids'].items())
            and selection['winners']==search.winners(selection['fids']), 'Frozen line scores or winners do not reproduce')
    result=publish(OUT/'line.json',dict(**bindings,fit_sha256=digest(OUT/'fit.json'),source=proof,
                                       original_search_winners=selection['winners'],**audit))
    markdown(fit,result)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','fit','line'))
    args=parser.parse_args()
    import torch
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.audit.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(args.stage)
