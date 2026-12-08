"""Publish ordinary SANA FF-UP FID400 with its matched two-arm clock."""
import numpy as np
from plot_common_native_final import matrix_sha

PANEL='sana_ff_up400'
TITLE='SANA · FID-selected final-call feed-forward UP weights'
ARMS=('stock','selected')
MEMORY='Selected deployment keeps two native transformer modules resident. Peak memory was not measured.'


def fit(plot,study,isolated,confirm):
    root=study.OUT
    train,_,mode=isolated.inputs()
    winner,up=confirm.selected_weight()
    sel=plot.read(root/'selection.json')
    stencil=plot.read(root/'stencil.json')
    smoke=plot.read(root/'smoke.json')
    base,positive=study.weights()
    gains=dict(study.ARMS)
    vertex=study.vertex(stencil['scores'])
    gain=vertex['gain']
    distinct=(gain is not None and study.cap.tensor_hash(study.physical(base,positive,gain)) not in
              {study.cap.tensor_hash(study.physical(base,positive,g)) for g in gains.values()})
    if distinct:
        gains['vertex']=gain
    plot.require(stencil['smoke']==plot.digest(root/'smoke.json') and stencil['protocol']==sel['protocol']==isolated.PROTOCOL
                 and sel['winner']==winner and set(sel['scores'])==set(sel['gains'])==set(sel['pngs'])
                 and sel['gains']==gains and winner==min(gains,key=sel['scores'].__getitem__)
                 and distinct==stencil['vertex_distinct'] and all(stencil[k]==v for k,v in vertex.items())
                 and all(stencil['scores'][a]==sel['scores'][a] for a in study.ARMS)
                 and all(sel['pngs'][a]==stencil['images'][a] for a in study.ARMS),
                 'Different FF-UP objective, endpoints or positive native trace')
    records=isolated.inventory(train,mode)
    plot.require(all(records),'Incomplete stock native traces')
    marker=root/'isolated_capture120.json'
    if marker.is_file():
        plot.require(plot.read(marker)==isolated.capture_receipt(train,mode,records),'Different ordered physical captures')
    for a,gain in sel['gains'].items():
        word=study.cap.tensor_hash(study.physical(base,positive,gain))
        for i,row in enumerate(train):
            name=row['filename']
            if a=='stock':
                sha=plot.read(study.paths(row)[2])['png']
            else:
                proof=plot.read(root/a/(name+'.json'))
                sha=plot.digest(study.LOCAL/a/(name+'.png'))
                plot.require((proof['id'],proof['weight'],proof['stock'],proof['protocol'],proof['png'])==
                             (row['id'],word,records[i],isolated.PROTOCOL,sha),'Different FF-UP measured suffix source')
            plot.require(sel['pngs'][a][i]==sha,'Different FF-UP image selection')
    return dict(winner=winner,gain=sel['gains'][winner],selection=plot.rel(root/'selection.json'),
                selection_sha256=plot.digest(root/'selection.json'),selected_sha256=sel['selected'],
                selected_tensor_sha256=study.cap.tensor_hash(up),positive_trace=smoke['positive_trace']['exact'],
                smoke_sha256=plot.digest(root/'smoke.json'),train_prompt_ids=[r['id'] for r in train])


def measured(plot,root,local,manifest,rows,groups,fit_result,end,paired):
    folder=root/'confirm400'
    marker=root/'confirmation.json'
    selection=root/'selection.json'
    archive=folder/'features.npz'
    clock=folder/'latency.json'
    run=plot.digest(folder/'run.json')
    ids=[r['id'] for r in rows]
    plot.require(end['new_ordinary_pngs']==800 and len(set(ids))==len(rows)==400
                 and set(ids).isdisjoint(fit_result['train_prompt_ids']) and end['run']==run
                 and end['features']==plot.digest(archive) and end['clock']==plot.digest(clock),
                 'Incomplete ordinary FF-UP comparison or foreign bank/clock')
    timing=plot.read(clock)
    plot.require(timing['run']==run and timing['ids']==ids[:13] and
                 all(set(timing[k])==set(ARMS) for k in ('measured_seconds','warmup_seconds','pngs'))
                 and set(end['pngs'])==set(end['median_seconds'])==set(end['scores'])==set(ARMS),'Different FF-UP clock arms')
    stems={r['filename'] for r in rows}
    with np.load(archive,allow_pickle=False) as z:
        plot.require(set(z.files)=={'ids','groups','reference',*ARMS} and z['ids'].tolist()==ids
                     and np.array_equal(z['groups'],groups),'Different FF-UP feature cohort or deletion groups')
        data={a:z[a] for a in (*ARMS,'reference')}
    plot.require(all(x.shape==(400,2048) and x.dtype==np.float32 and np.isfinite(x).all() for x in data.values()),
                 'Incomplete clean Inception features')
    stats=paired(dict(stock=data['stock'],offset=data['selected']),data['reference'],groups)
    scores={'stock':stats['scores']['stock'],'selected':stats['scores']['offset']}
    plot.require(all(abs(scores[a]-end['scores'][a])<1e-7 for a in ARMS) and abs(end['delta']-stats['delta'])<1e-7
                 and np.allclose(end['t95'],stats['t95'],rtol=0,atol=1e-7)
                 and np.allclose(end['deleted'],stats['deleted'],rtol=0,atol=1e-7),'Ordinary FF-UP FIDs or paired interval changed')
    pending=[]
    for a,label,style in [('stock','Released SANA NVFP4','svd'),('selected','FID-selected FF-UP','gain')]:
        hashes=end['pngs'][a]
        sec=timing['measured_seconds'][a]
        warm=timing['warmup_seconds'][a]
        med=end['median_seconds'][a]
        plot.require(len(hashes)==400 and hashes[:13]==timing['pngs'][a] and len(warm)==3 and len(sec)==10
                     and all(np.isfinite(s) and s>0 for s in warm+sec) and med==np.median(sec),
                     'Wrong arm clock, warmup, median or timed-image source')
        image_dir=local/'confirm400'/a
        plot.require(stems=={p.stem for p in image_dir.glob('*.png')}=={p.stem for p in (folder/a).glob('*.json')},
                     'Different ordinary FF-UP PNG inventory')
        for i,(r,sha) in enumerate(zip(rows,hashes,strict=True)):
            rec=plot.read(folder/a/(r['filename']+'.json'))
            plot.require(rec==dict(run=run,id=r['id'],seed=r['seed'],arm=a,order=list(ARMS if i%2==0 else ARMS[::-1]),png=sha)
                         and plot.digest(image_dir/(r['filename']+'.png'))==sha,'Different FF-UP ordinary source pixels')
        params=dict(feature_key=a,reference_key='reference',feature_array_sha256=matrix_sha(data[a]),
                    reference_array_sha256=matrix_sha(data['reference']),required_native_modules=2 if a=='selected' else 1,
                    timed_resident_native_modules=2,selected_weight=fit_result['selected_sha256'],peak_memory_bytes=None)
        arm=plot.Arm(archive,end['features'],scores[a],dict(seconds=sec,median_seconds=med),params,[a],a,label,style)
        row=plot.development_row('sana',PANEL,arm,400,ids,plot.digest(manifest),20,marker,clock,selection)
        pending.append(dict(row,feature_path=plot.rel(archive),feature_sha256=end['features']))
    ratio=end['median_seconds']['selected']/end['median_seconds']['stock']
    plot.require(ratio==end['latency_ratio'] and end['promoted']==(stats['delta']<0 and ratio<=1.05),'Wrong FF-UP advancement receipt')
    pair=dict(model='sana',protocol=PANEL,contrast='selected_minus_stock',primary=True,candidate='selected',baseline='stock',
              difference=stats['delta'],approximate_t95=stats['t95'],groups=10,source=plot.rel(marker),source_sha256=plot.digest(marker))
    return pending,pair


def collect(plot,points,intervals):
    root=plot.RESULTS/'sana/ff_up_fid_v1'
    marker=root/'confirmation.json'
    if not marker.is_file():
        return
    import sana_ff_up_fid as study
    import sana_ff_up_confirm as confirm
    import sana_ff_up_isolated as isolated
    plot.require(root==study.OUT and plot.digest(root/'protocol.json')==isolated.PROTOCOL,'Different FF-UP protocol')
    end=plot.read(marker)
    selected=fit(plot,study,isolated,confirm)
    identity=dict(protocol=isolated.PROTOCOL,selection=selected['selection_sha256'],winner=selected['winner'])
    plot.require(all(end[k]==v for k,v in identity.items()),'Different frozen FF-UP winner')
    evidence={k:v for k,v in selected.items() if k!='train_prompt_ids'}
    evidence.update(source=plot.rel(marker),source_sha256=plot.digest(marker),new_ordinary_pngs=end['new_ordinary_pngs'])
    if selected['winner']=='stock':
        plot.require(end==dict(**identity,new_ordinary_pngs=0) and not (root/'confirm400').exists(),'Unexpected deployment after FF-UP stock selection')
        return dict(status='closed_stock',**evidence)
    manifest=study.cap.midpoint.CONFIRM
    rows=plot.read(manifest)
    required=dict(protocol=isolated.PROTOCOL,selection=selected['selection_sha256'],manifest=plot.digest(manifest),
                  embeddings=study.cap.head.panels.embeddings(rows,encode=False),groups=study.cap.head.panels.group_receipt(rows),
                  physical=selected['selected_sha256'])
    plot.require(plot.read(root/'confirm400/run.json')==required,'Different conditioning, cohort, physical UP or deletion groups')
    fresh,pair=measured(plot,root,study.LOCAL,manifest,rows,confirm.groups(rows),selected,end,confirm.paired)
    points.extend(fresh)
    intervals.append(pair)
    return dict(status='measured',**evidence,scores=end['scores'],paired=pair,median_seconds=end['median_seconds'],
                latency_ratio=end['latency_ratio'],promoted=end['promoted'],bank=fresh[0]['feature_path'],bank_sha256=end['features'],
                timing=fresh[0]['timing_source'],timing_sha256=end['clock'],memory=MEMORY)


def markdown(report):
    if report is None:
        return []
    source=report['source'].removeprefix('results/')
    if report['status']=='closed_stock':
        return [f"The FF-UP fit selected stock and generated zero ordinary confirmation images. [Receipt](../../{source})",'']
    lo,hi=report['paired']['approximate_t95']
    return ['### SANA final-call feed-forward UP','',
            f"On 400 held-out prompts, stock scored {report['scores']['stock']:.4f} and the selected "
            f"UP scored {report['scores']['selected']:.4f}. Selected minus stock was {report['paired']['difference']:+.4f} "
            f"with paired 95% prompt-deletion interval [{lo:+.4f}, {hi:+.4f}]. "
            f"The selected/stock median latency ratio was {report['latency_ratio']:.4f}×. "
            f"Both arms were timed with the original and patched native transformer modules resident. "
            f"Peak VRAM was unmeasured. [Measurement](../../{source})",'']
