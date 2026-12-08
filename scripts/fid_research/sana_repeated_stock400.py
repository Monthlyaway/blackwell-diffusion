"""Compare ordinary SANA FID and BF16 feature gaps against three physical stock realizations."""
from itertools import combinations, permutations
from pathlib import Path

import numpy as np

from pixart_last_step_paired2000 import groups
from pixart_poll_winner import store_result
from sana_mjhq_channel_optimizer import save_bank
import sana_mjhq_channel_holdout as parent
import sana_mjhq_crossfit_confirm as cross
import sana_physical_head_capture as physical
from sana_offset_gradients import OUT as OFFSET
from verify_deployment_table import gaussian_fid
from verify_flux_prompt_gain import digest, read, require

STUDY = parent.OUT
OUT = STUDY.parent / 'repeated_stock400_v1'
BASES = ('channel_stock','offset_stock','head_stock')


def cross_statistics(stocks, image, teacher):
    s = np.asarray(stocks, dtype=float)
    require(s.ndim==3 and len(s)==3 and s.shape[1:]==image.shape==teacher.shape and
            np.isfinite(s).all() and np.isfinite(image).all() and np.isfinite(teacher).all(), 'Wrong feature shapes')
    def inner(a,b):
        return np.einsum('ij,ij->i',a,b)
    distance = np.mean([inner(a-b,a-b) for a,b in combinations(s,2)],axis=0)
    gap = np.mean([inner(a-teacher,a-teacher) for a in s],axis=0)
    naive = np.mean([inner(image-a,teacher-a) for a in s],axis=0)
    corrected = np.mean([inner(image-a,teacher-b) for a,b in permutations(s,2)],axis=0)
    # Reusing the same stock draw on both sides adds one empirical within-prompt variance.
    require(np.allclose(naive-corrected,distance/2,atol=1e-9,rtol=1e-10), 'Shared-stock correction identity failed')
    return dict(stock_variance=distance/2, independent_alignment=corrected,
                squared_distance_to_bf16_change=inner(image-teacher,image-teacher)-gap,
                excess_displacement_energy=np.mean([inner(image-a,image-a) for a in s],axis=0)-distance)


def load_group(directory,rows,reference,*,head):
    active='candidate' if head else 'offset'
    rec=read(directory/'confirmation.json')
    ex=read(directory/'confirm400/execution.json')
    chosen=read(directory/('selection.json' if head else 'mjhq_selection.json'))
    require(chosen['winner']==active and rec['new_ordinary_pngs' if head else 'new_confirm_images']==800 and
            rec['features']==digest(directory/'confirm400/features.npz') and
            ex['manifest' if head else 'panel']==digest(parent.cap.midpoint.CONFIRM) and
            ex['selection']==rec['selection']==digest(directory/('selection.json' if head else 'mjhq_selection.json')),
            'Different or incomplete endpoint cohort')
    image_root=(physical.LOCAL if head else directory)/'confirm400'
    for a in ('stock',active):
        hashes=[digest(image_root/a/(r['filename']+'.png')) for r in rows]
        require(hashes==rec['images' if head else 'pngs'][a],'Different ordinary pixels')
    with np.load(directory/'confirm400/features.npz',allow_pickle=False) as f:
        require(f['ids'].tolist()==[r['id'] for r in rows] and np.array_equal(f['groups'],groups(rows)),
                'Different prompt or group ordering')
        own_reference = f['reference'].astype(float)
        require(own_reference.shape==reference.shape and np.isfinite(own_reference).all(), 'Invalid reference features')
        data={a:f[a].astype(float) for a in ('stock',active)}
    own={a:gaussian_fid(x,own_reference) for a,x in data.items()}
    require(all(abs(own[k]-rec['scores'][k])<1e-7 for k in data),'Original image FID does not reproduce')
    canonical={a:gaussian_fid(x,reference) for a,x in data.items()}
    audit=dict(original_scores=own,common_reference_scores=canonical,
               score_change={a:canonical[a]-own[a] for a in data},
               max_feature_difference=float(np.max(np.abs(own_reference-reference))),
               relative_feature_l2=float(np.linalg.norm(own_reference-reference)/np.linalg.norm(reference)),
               feature_bank=digest(directory/'confirm400/features.npz'))
    return data['stock'],data[active],digest(directory/'confirm400/execution.json'),audit


def run():
    checks={STUDY:('holdout.verified.sha256','holdout_completion.json'),cross.OUT:('confirm.verified.sha256','confirm_completion.json')}
    for root,(marker,done) in checks.items():
        require((root/marker).read_text().split()==[digest(root/done),str((root/done).relative_to(parent.ROOT))],
                'Missing verified four-arm or cross-fitted endpoint')
    hold=read(STUDY/'holdout_result.json')
    second=read(cross.OUT/'confirm_result.json')
    require(read(STUDY/'holdout_completion.json')['result_sha256']==digest(STUDY/'holdout_result.json') and
            read(cross.OUT/'confirm_completion.json')['result']==digest(cross.OUT/'confirm_result.json') and
            second['parent_result_sha256']==digest(STUDY/'holdout_result.json'),'Different measured channel controls')
    rows=read(parent.cap.midpoint.CONFIRM)
    ids=np.array([r['id'] for r in rows])
    data={}
    for arm,h in hold['ordinary']['feature_sha256'].items():
        p=STUDY/'confirm/features'/(arm+'.npz')
        require(digest(p)==h, 'Changed native or BF16 data')
        with np.load(p,allow_pickle=False) as f:
            require(np.array_equal(f['ids'],ids),'Different parent IDs')
            data[arm]=f['features'].astype(float)
    real=data.pop('reference')
    require(all(abs(gaussian_fid(x,real)-hold['fids'][a])<1e-7 for a,x in data.items()),'Different source FID')
    uni=cross.OUT/'confirm/features/native_crossfit.npz'
    require(digest(uni)==read(cross.OUT/'confirm/quality.json')['feature_sha256'], 'Changed crossfit features')
    with np.load(uni,allow_pickle=False) as f:
        require(np.array_equal(f['ids'],ids),'Different crossfit order')
        uniform=f['features'].astype(float)
    require(abs(gaussian_fid(uniform,real)-second['fids']['native_crossfit'])<1e-7,'Crossfit score mismatch')
    s0=data['native_stock']
    s1,offset,e1,offset_ref=load_group(OFFSET,rows,real,head=False)
    s2,fit_head,e2,head_ref=load_group(physical.OUT,rows,real,head=True)
    hardware=read(STUDY/'holdout_protocol.json')['stock_transformer']
    require(read(physical.cap.PARENT)['stock_transformer']==hardware and
            read(physical.OUT/'confirm400/execution.json')['native']==hardware and
            len({hold['execution_sha256'],e1,e2})==3 and
            read(STUDY/'confirm/execution.json')['embeddings_sha256']==
            read(OFFSET/'confirm400/execution.json')['embeddings']==read(physical.OUT/'confirm400/execution.json')['embeddings'],
            'Different native release, embeddings or repeated execution')
    banks=dict(zip(BASES,(s0,s1,s2),strict=True))
    fitted=dict(channel=data['native_selected'],uniform=uniform,offset=offset,head=fit_head)
    banks.update(fitted)
    labels=groups(rows)
    tables=[]
    for group in [None,*range(10)]:
        keep=slice(None) if group is None else labels!=group
        tables.append({a:gaussian_fid(x[keep],real[keep]) for a,x in banks.items()})
    controls={a:tables[0][a] for a in BASES}
    inside=dict(channel=BASES[0],uniform=BASES[0],offset=BASES[1],head=BASES[2])
    paired={}
    geom={}
    archive=dict(ids=ids,groups=labels)
    for arm,x in fitted.items():
        score=tables[0][arm]
        weights={k:-1/3 for k in BASES}
        pooled=parent.cfg.contrast(tables,dict(weights,**{arm:1.0}))
        paired[arm]=dict(score=score,same_study_delta=score-controls[inside[arm]],
                         compared_to_each_stock={a:score-v for a,v in controls.items()},minus_average=pooled)
        vals=cross_statistics((s0,s1,s2),x,data['bf16_stock'])
        geom[arm]={k:float(v.mean()) for k,v in vals.items()}
        archive.update({arm+'_'+k:v for k,v in vals.items()})
    save_bank(OUT/'rows.npz',**archive)
    inputs=[STUDY/'holdout_completion.json',STUDY/'holdout_result.json',cross.OUT/'confirm_completion.json',
            cross.OUT/'confirm_result.json',OFFSET/'confirmation.json',physical.OUT/'confirmation.json',
            parent.cap.midpoint.CONFIRM,OUT/'design.md',OUT/'reference_replay.md',Path(__file__)]
    store_result(OUT/'result.json',dict(n=len(ids),reference_extractions=dict(offset=offset_ref,head=head_ref),controls=controls,paired=paired,geometry=geom,delete_scores=tables[1:],
                 sources={str(p.resolve().relative_to(parent.ROOT)):digest(p) for p in inputs},rows_sha256=digest(OUT/'rows.npz')))


if __name__=='__main__':
    run()
