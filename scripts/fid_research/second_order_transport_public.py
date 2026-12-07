"""Prospective comparison of three FID supervisors on the same released SANA head variants."""
import argparse
import fcntl
from pathlib import Path

import numpy as np

from compare_flux_supervisors import read_feature
from pixart_last_step_paired2000 import objhash
from pixart_poll_winner import store_result
from sana_public_velocity_fd_fid import ARMS, PASSES
from second_order_transport import Transport
import second_order_transport_study as study

OUT,ROOT,HEAD,DONOR,STOCK=study.OUT,study.ROOT,study.HEAD,study.DONOR,study.STOCK
read,digest,require,record=study.read,study.digest,study.require,study.record


def bind():
    _,_,_,design=study.register()
    spec=design['prospective']
    require(spec['arms']==ARMS and digest(HEAD/'protocol.json')==spec['head_protocol_sha256']
            and digest(DONOR/'protocol.json')==spec['donor_protocol_sha256']
            and digest(STOCK/'protocol.json')==spec['anchor_protocol_sha256'],'Changed prospective source families')
    path=OUT/'prospective_protocol.json'
    if not path.exists():
        require(not any((d/p).exists() for d in (HEAD,DONOR) for p in (*PASSES,'confirm')),
                'Bind transport and its image-evaluation reader before new image sessions')
    meta=dict(design=digest(OUT/'protocol.json'),code=study.code_proof(),
              driver=digest(Path(__file__).resolve()),scorers=list(study.METHODS),source_protocols={
              d.name:digest(d/'protocol.json') for d in (HEAD,DONOR,STOCK)})
    record(path,meta,immutable=True)
    return spec


def checked_bank(folder,rows,source,ordinary,scorer,indices):
    require(ordinary['n']==len(rows) and len({r['id'] for r in rows})==len(rows),'Invalid panel population')
    chosen=np.asarray(indices)
    path=folder/'features'/(source+'.npz')
    expected=dict(scorer,run=ordinary['run'],source=source,ordered_receipts_sha256=ordinary['ordered_receipts_sha256'])
    matrix,meta=read_feature(path,rows,ordinary['feature_sha256'][source],expected)
    hashes=meta['image_hashes']
    require(matrix.dtype==np.float32 and len(hashes)==len(rows),'Invalid marker precision or image hashes')
    for j in chosen:
        r=rows[j]
        if source=='reference':
            require(digest(Path(r['reference_image']))==hashes[j],'Reference JPEG differs from scored source')
        else:
            receipt=read(folder/'rows'/(r['filename']+'.json'))
            require(receipt['id']==r['id'] and receipt['seed']==r['seed'] and receipt['run']==ordinary['run']
                    and receipt['images'][source]==hashes[j]==digest(folder/'images'/source/(r['filename']+'.png')),
                    'Native PNG, seed or row receipt changed')
    return matrix[chosen].astype(np.float64)


def anchor(spec):
    src=read(STOCK/'protocol.json')
    rows=read(ROOT/spec['anchor_manifest'])
    end=read(STOCK/'completion.json')
    receipt=read(STOCK/'confirmation.json')
    require(digest(STOCK/'verified.sha256')==spec['anchor_verified_sha256'] and
            digest(STOCK/'completion.json')==spec['anchor_completion_sha256'] and end['status']=='measured'
            and end['confirmation_sha256']==digest(STOCK/'confirmation.json')
            and end['run']==receipt['ordinary']['run']==digest(STOCK/'execution.json')
            and digest(ROOT/spec['anchor_manifest'])==src['manifest_sha256']==receipt['manifest_sha256']
            and objhash(rows)==src['ordered_rows_sha256'] and len(rows)==end['n']==400
            and src['physical']['public_nvfp4']==read(HEAD/'protocol.json')['release'],'Unmatched released SANA anchor')
    return [checked_bank(STOCK/'ordinary',rows,a,receipt['ordinary'],src['scorer'],np.arange(len(rows)))
            for a in ('public_nvfp4','reference')]


def moment_folder(phase,receipt):
    attempt=receipt['attempt']
    folder=HEAD/phase/'attempts'/attempt/phase
    require(len(attempt)==32 and all(s in '0123456789abcdef' for s in attempt)
            and receipt['folder']==str(folder.relative_to(ROOT)), 'Different static-head attempt folder')
    return folder


def search_data(phase,rows,ix,gate,choice):
    head=read(HEAD/'protocol.json')
    donor=read(DONOR/'protocol.json')
    source=choice['sessions'][phase]
    prior=read(DONOR/phase/'completion.json')
    extra=read(HEAD/phase/'completion.json')
    p_root=DONOR/phase
    h_root=moment_folder(phase,extra)
    p_ex,h_ex=read(p_root/'execution.json'),read(h_root/'execution.json')
    require(gate['static_study']==digest(HEAD/'selection.json') and gate['sibling']==digest(DONOR/'selection.json')
            and choice['protocol']==digest(HEAD/'protocol.json') and source['donor_completion']==digest(DONOR/phase/'completion.json')
            and source['moment_completion']==digest(HEAD/phase/'completion.json')
            and source['donor_run']==prior['run']==prior['ordinary']['run']==digest(p_root/'execution.json')
            and source['moment_run']==extra['run']==extra['ordinary']['run']==digest(h_root/'execution.json')
            and source['embeddings']==p_ex['embeddings_sha256']==h_ex['embeddings']
            and p_ex['protocol_sha256']==digest(DONOR/'protocol.json') and h_ex['protocol']==digest(HEAD/'protocol.json')
            and p_ex['stage']==h_ex['stage']==phase and p_ex['scorer']==h_ex['scorer']==head['scorer']
            and objhash(rows)==p_ex['cohort']['ordered_rows_sha256']==h_ex['cohort']['ordered_rows_sha256']
            and {a:p_ex['physical'][a] for a in ARMS[:2]}=={a:head['physical'][a] for a in ARMS[:2]}
            and h_ex['physical']=={'moment':head['physical']['moment']}
            and p_ex['physical']==donor['physical'],'Wrong physical SANA study, source bank, or paired rows')
    data={}
    for a in ARMS:
        folder,e=(h_root,extra) if a=='moment' else (p_root,prior)
        require(source['feature_sha256'][a]==e['ordinary']['feature_sha256'][a],'Search bank differs from sealed ordinary measurements')
        data[a]=checked_bank(folder,rows,a,e['ordinary'],head['scorer'],ix)
    reference=checked_bank(p_root,rows,'reference',prior['ordinary'],head['scorer'],ix)
    other=checked_bank(h_root,rows,'reference',extra['ordinary'],head['scorer'],ix)
    require(np.array_equal(reference,other),'Different measured reference in native sessions')
    return data,reference


def scores(metric,data,reference):
    n=len(reference)
    require(set(data)==set(ARMS) and n==study.N,'Wrong query budget or head variants')
    raw={a:study.fid_terms(data[a],reference)['fid'] for a in ARMS}
    return {a:metric.paired(data[a],data['stock'])(np.arange(n))|dict(raw=raw[a]-raw['stock'],raw_fid=raw[a]) for a in ARMS}


def choices(per_phase):
    mean={m:{a:float(np.mean([v[a][m] for v in per_phase.values()])) for a in ARMS} for m in study.METHODS}
    require(set(per_phase)==set(PASSES) and all(np.isfinite(list(v.values())).all() for v in mean.values()),'Incomplete repeated search')
    return mean,{m:min(ARMS,key=v.__getitem__) for m,v in mean.items()}


def select(spec):
    path=OUT/'prospective_choices.json'
    if not path.exists():
        require(not any((d/'confirm').exists() for d in (HEAD,DONOR)), 'Freeze subset choices before opening either shared holdout')
    head=read(HEAD/'protocol.json')
    rows=read(ROOT/head['panels']['search']['manifest'])
    ix=study.strata(rows)
    require(spec['query_subset_ids']==[rows[j]['id'] for j in ix],'Different stratified budget')
    gate=read(HEAD/'both_selections.json')
    choice=read(HEAD/'selection.json')
    ab,ar=anchor(spec)
    metric=Transport(ab,ar,study.RANK)
    parts={p:scores(metric,*search_data(p,rows,ix,gate,choice)) for p in PASSES}
    avg,winners=choices(parts)
    out=dict(protocol=digest(OUT/'prospective_protocol.json'),anchor=digest(STOCK/'completion.json'),
             parent=digest(HEAD/'both_selections.json'),native_sources=choice['sessions'],
             subset=spec['query_subset_ids'],ridge=metric.ridge,top_sandwich_trace_fraction=metric.trace_fraction,
             sessions=parts,average_scores=avg,choices=winners)
    store_result(path,out)
    return read(path)


def heldout(spec):
    decision=select(spec)
    path=HEAD/'completion.json'
    require((HEAD/'verified.sha256').read_text().strip()==digest(path)+'  '+str(path.relative_to(ROOT)),
            'Await full three-arm CPU verification')
    end=read(path)
    report=read(HEAD/'confirmation.json')
    native=read(HEAD/'confirm/completion.json')
    head=read(HEAD/'protocol.json')
    folder=moment_folder('confirm',native)
    ex=read(folder/'execution.json')
    rows=read(ROOT/head['panels']['confirm']['manifest'])
    require(end['status']=='measured' and end['n']==len(rows)==400 and end['confirmation_sha256']==digest(HEAD/'confirmation.json')
            and end['both_selections']==decision['parent']==report['both_selections_sha256']==ex['gate']
            and report['holdout_completion_sha256']==digest(HEAD/'confirm/completion.json')
            and report['protocol']==ex['protocol']==digest(HEAD/'protocol.json')
            and ex['stage']=='confirm' and ex['arms']==ARMS and ex['physical']==head['physical']==report['physical']
            and native['run']==native['ordinary']['run']==digest(folder/'execution.json')
            and report['features']==native['ordinary']['feature_sha256'] and objhash(rows)==ex['cohort']['ordered_rows_sha256'],
            'Unmatched independent three-arm confirmation')
    ix=np.arange(len(rows))
    r=checked_bank(folder,rows,'reference',native['ordinary'],head['scorer'],ix)
    target={a:study.fid_terms(checked_bank(folder,rows,a,native['ordinary'],head['scorer'],ix),r)['fid'] for a in ARMS}
    require(max(abs(v-report['fids'][a]) for a,v in target.items())<1e-7,'Could not reproduce measured holdout FID')
    best=min(ARMS,key=target.__getitem__)
    def contrast(a,b):
        if a==b:
            return dict(delta=0.,t95=[0.,0.])
        forward=a+'_minus_'+b
        sign=1. if forward in report['contrasts'] else -1.
        v=report['contrasts'][forward if sign==1. else b+'_minus_'+a]
        require(abs(target[a]-target[b]-sign*v['value'])<1e-7, 'Paired interval points to another contrast')
        return dict(delta=sign*v['value'],t95=sorted(sign*q for q in v['t95']))
    picks=decision['choices']
    result=dict(selection=digest(OUT/'prospective_choices.json'),source=digest(path),scores=target,best=best,
                choices=picks,regret={m:target[a]-target[best] for m,a in picks.items()},
                selected_minus_stock={m:contrast(a,'stock') for m,a in picks.items()},
                second_minus_first=contrast(picks['second'],picks['first']),second_minus_raw=contrast(picks['second'],picks['raw']),
                raw_minus_first=contrast(picks['raw'],picks['first']),native_median_seconds=report['seconds'])
    store_result(OUT/'prospective_result.json',result)
    return result


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('register','select','holdout'))
    stage=cli.parse_args().stage
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.prospective.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spec=bind()
        if stage=='select':
            select(spec)
        elif stage=='holdout':
            print(heldout(spec),flush=True)
