"""Cross two measured FLUX-dev native gain panels with the same three real image banks."""
from pathlib import Path
import numpy as np
from scipy.stats import t

import flux_dev_pooled_fid as study
from pixart_trajectory_metric import training_reference
from sana_budget_fid_math import FixedReference
from search_fid_features import fid_terms
from verify_deployment_table import gaussian_fid
import verify_flux_prompt_gain as archive

ROOT=archive.ROOT
OUT=ROOT/'results/flux_dev/pooled_reference_transfer_v1'
require,read,digest=archive.require,archive.read,archive.digest
arms=('unit','challenger')


def cell(images,real,groups):
    n=len(images['unit'])
    lo=np.arange(n)
    bank=FixedReference(real).bind(np.vstack([images[k] for k in arms]))
    terms={k:fid_terms(images[k],real) for k in arms}
    for key,idx in zip(arms,(lo,lo+n),strict=True):
        require(abs(bank.fid(idx)-terms[key]['fid'])<1e-7 and
                abs(gaussian_fid(images[key],real)-terms[key]['fid'])<1e-7,'Different endpoint image FID')
    delta={k:terms['challenger'][k]-terms['unit'][k] for k in ('fid','mean_squared_distance','covariance_distance')}
    require(abs(delta['fid']-delta['mean_squared_distance']-delta['covariance_distance'])<1e-7,'Wrong decomposition')
    drops=[]
    for removed in groups:
        kept=np.setdiff1d(lo,removed)
        drops.append(bank.fid(kept+n)-bank.fid(kept))
    radius=float((len(groups)-1)/np.sqrt(len(groups))*np.std(drops,ddof=1)*t.ppf(.975,len(groups)-1))
    return dict(n=n,real_n=len(real),terms=terms,delta=delta,generated_only_delete_deltas=drops,
                conditional_t95=[delta['fid']-radius,delta['fid']+radius])


def main():
    done=study.OUT/'completion.json'
    require(done.is_file(),'Wait for completed ordinary quality and timing')
    measured=read(done)
    design=read(study.SOURCE/'design.json')
    small=read(Path(design['search']['path']))[:128]
    extra=read(study.OUT/'new_fit128.json')
    confirm=read(Path(design['confirm']['path']))[:256]
    records=[]
    sources=[OUT/'design.md',Path(__file__),done,study.OUT/'selection.json',archive.OUT/'selection.json',archive.OUT/'outcome.json']
    for split,rows,marker in [('train',small,archive.OUT/'selection.json'),('holdout',extra,archive.OUT/'outcome.json')]:
        proof=archive.OUT/(split+'_sources.json')
        ids,bank=archive.open_bank(split,read(marker)['sources'])
        require(ids==[r['id'] for r in rows],'Changed pooled row order')
        for row in read(proof)['rows']:
            require(all(digest(ROOT/img['image'])==img['image_sha256'] for img in row['images'].values()),
                    'Changed training PNG or JPEG')
        sources.append(proof)
        records.append(bank)
    train={k:np.concatenate([b[k] for b in records]) for k in (*arms,'reference')}
    _,old,_,_,real,real_sha=study.prior_panel(design,confirm,small)
    role=measured['sources'][study.POOLED]
    candidate=ROOT/role['path']
    require(digest(candidate)==role['sha256'] and read(study.OUT/'selection.json')['gains']==[1.,1.0625]
            and real_sha==measured['reference'],'Different frozen gain or feature matrix')
    with np.load(candidate,allow_pickle=False) as data:
        require(data['ids'].tolist()==[r['id'] for r in confirm],'Different confirmation order')
        picked=data['features']
    require(len({r['id'] for r in small+extra+confirm})==512,'Overlap between generated panels')
    large=training_reference(small+extra+confirm)
    refs={'train256':train['reference'],'confirm256':real,'fixed2500':large}
    panels={'train':train,'confirm':dict(unit=old[(1.,1.)],challenger=picked)}
    groups=np.random.default_rng(20261207).permutation(256).reshape(8,-1)
    grid={s:{r:cell(b,x,groups) for r,x in refs.items()} for s,b in panels.items()}
    for role in arms:
        fitted=read(study.OUT/'selection.json')['scores'][role]['pooled']
        original=measured['scores'][study.UNIT if role=='unit' else study.POOLED]
        require(abs(grid['train']['fixed2500']['terms'][role]['fid']-fitted)<1e-7 and
                abs(grid['confirm']['confirm256']['terms'][role]['fid']-original)<1e-7,'Original image FID not reproduced')
    a,b,c,d=[grid[s][ref]['delta']['fid'] for s,ref in
             [('train','fixed2500'),('confirm','fixed2500'),('train','confirm256'),('confirm','confirm256')]]
    gen=[b-a,d-c]
    ref=[d-b,c-a]
    attribution=dict(observed_change=d-a,generation_first_and_last=gen,reference_last_and_first=ref,
                     generation_average=np.mean(gen).item(),reference_average=np.mean(ref).item())
    require(abs(np.mean(gen)+np.mean(ref)-(d-a))<1e-9,'Additive path identity failed')
    sources.extend([study.SOURCE/'design.json',study.OUT/'new_fit128.json',ROOT/'results/fid_protocol/real_fit2500/real_fit2500.json',
                    candidate,Path(fid_terms.__code__.co_filename),Path(gaussian_fid.__code__.co_filename)])
    study.store_result(OUT/'result.json',dict(grid=grid,attribution=attribution,omitted=groups.tolist(),
                       input_sha256={str(p.relative_to(ROOT)):digest(p) for p in sources}))
    print('Dev physical high minus unit by real reference', {s:{r:v['delta']['fid'] for r,v in row.items()} for s,row in grid.items()},attribution)


if __name__=='__main__':
    main()
