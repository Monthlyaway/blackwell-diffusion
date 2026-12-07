"""Read verified image-FID search and held-out timings for two released SANA output-head studies."""
import hashlib

import numpy as np

from compare_flux_supervisors import read_feature
from pixart_scope_baselines400 import timing_order, validate_timing
from plot_sana_public import verified
import sana_public_velocity_fid as ls
import sana_public_velocity_fd_fid as fd

SCHEDULE = 'sana_head_schedule400'
STATIC = 'sana_head_static400'
TITLES = {SCHEDULE:'SANA · output-head schedule', STATIC:'SANA · static output heads'}
PROTOCOLS = {SCHEDULE:'a31b91a6044605e92a465a269fad52d8fe562f2018a6c99ad5730d2d3fddd8c5',
             STATIC:'18a0e358eb41491f2469aa41e0f3cedd7aada9ad52da8f3239ff4ab50af9d52c'}
LABEL = {'stock':'Released head','static':'Paired LS, all steps','late':'Paired LS, steps 9–20',
         'moment':'Velocity Fréchet, all steps'}
STYLE = {'stock':'official','static':'local','late':'gain','moment':'gain'}
PASSES = ('search-a','search-b')
require = ls.require


def near(actual,expected):
    require(np.isfinite(actual) and np.isfinite(expected) and abs(actual-expected)<1e-7,'Different image FID or paired statistic')


def cohorts(plot,spec):
    infos = spec.get('panels') or spec['panel_audit']['panels']
    data = {}
    for key in ('search','confirm'):
        info = infos[key]
        path = plot.ROOT/info['manifest']
        rows = plot.read(path)
        require(plot.digest(path)==info['manifest_sha256'] and ls.objhash(rows)==info['ordered_rows_sha256']
                and len(rows)==info['n']==info['reference_jpeg_count']==400 and len({r['id'] for r in rows})==400
                and ls.objhash(ls.study.groups(rows).tolist())==info['groups_sha256'],'Unmatched 400-prompt image cohort')
        data[key] = rows,info
    train,holdout = (data[k][0] for k in ('search','confirm'))
    require(not {r['id'] for r in train}.intersection(r['id'] for r in holdout),'Repeated prompt in held-out image FID')
    return data


def phase(plot,metrics,root,spec,stage,arms,cohort,*,static=False,selection=None,gate=None,deletes=False):
    """The full producer verification checks PNG bytes and every GPU hook. Revalidate the scored banks and run."""
    rows,info=cohort
    head=root/stage
    report=plot.read(head/'completion.json')
    folder=head
    if static:
        attempt=report['attempt']
        require(len(attempt)==32 and all(c in '0123456789abcdef' for c in attempt),'Invalid static-head session')
        folder=head/'attempts'/attempt/stage
        require(report['folder']==plot.rel(folder),'Static-head report uses another session')
    ex=plot.read(folder/'execution.json')
    run=plot.digest(folder/'execution.json')
    order=ls.objhash(ls.orders(rows,arms,'masked-kv/'+stage))
    physical={a:spec['physical'][a] for a in arms}
    require(ex['stage']==stage and ex.get('protocol',ex.get('protocol_sha256'))==plot.digest(root/'protocol.json')
            and ex['physical']==physical and ex['arms']==arms and ex['scorer']==spec['scorer'] and ex['cohort']==info
            and ex['order_sha256']==order and report['run']==run,'Wrong physical model, cohort or stage')
    if static:
        require(ex['gate']==gate and ex['process']==report['process'] and ex['embeddings']==report['embeddings']
                and report['observed']['count']==len(rows)*len(arms),'Different static trace or selection lock')
        processes=[tuple(ex['process'])]
        if stage=='confirm':
            hashes=[]
            for a in arms:
                for r in rows:
                    fp=folder/'observed'/a/(r['filename']+'.json')
                    obs=plot.read(fp)
                    require((obs['run'],obs['id'],obs['seed'],obs['arm'],obs['heads'])==(run,r['id'],r['seed'],a,[a]*20),
                            'Different physical output-head trace')
                    hashes.append(plot.digest(fp))
            require(ls.objhash(hashes)==report['observed']['ordered_sha256'],'Changed held-out native trace receipts')
    else:
        require(ex['selection']==selection and report['resident_after_restore']==spec['weights']
                and report['calls']['observed_schedule']=={a:ls.SCHEDULE[a] for a in arms}
                and report['calls']['unique_images']==len(rows)*len(arms),'Different output-head schedules')
        processes=[tuple(x) for x in report['calls']['processes']]
    ordinary=report['ordinary']
    require(processes and ordinary['run']==run and ordinary['n']==len(rows) and ordinary['order_sha256']==order
            and set(ordinary['feature_sha256'])=={'reference',*arms} and set(ordinary['scores'])==set(arms),
            'Wrong ordinary image realization')
    banks={}
    for a in ['reference',*arms]:
        path=folder/'features'/(a+'.npz')
        sha=ordinary['feature_sha256'][a]
        mat,meta=read_feature(path,rows,sha,dict(spec['scorer'],run=run,source=a,ordered_receipts_sha256=ordinary['ordered_receipts_sha256']))
        require(mat.dtype==np.float32 and len(meta['image_hashes'])==len(rows),'Expected clean image features')
        if a=='reference':
            require(ls.objhash(meta['image_hashes'])==info['references_sha256'],'Different scored real JPEG order')
        banks[a]=(sha,mat)
    scores={a:float(metrics.fid(banks[a],banks['reference'])) for a in arms}
    for a in arms:
        near(scores[a],ordinary['scores'][a]['fid'])
    omitted={}
    if deletes:
        labels=ls.study.groups(rows)
        for cut in range(10):
            keep=labels!=cut
            # Include original archive and the explicit group assignment in the content-addressed score key.
            subset={a:(f'{h}/{info["groups_sha256"]}/drop-{cut}',m[keep]) for a,(h,m) in banks.items()}
            for a in arms:
                omitted.setdefault(a,[]).append(metrics.fid(subset[a],subset['reference']))
    return dict(run=run,folder=folder,completion=plot.digest(head/'completion.json'),report=report,fids=scores,deleted=omitted,
                processes=processes,embeddings=ex.get('embeddings',ex.get('embeddings_sha256')),
                real_matrix=hashlib.sha256(np.ascontiguousarray(banks['reference'][1]).view(np.uint8)).hexdigest())


def interval(value,deleted,receipt):
    expected=ls.confidence(value,deleted)
    require(len(receipt['deleted'])==10 and len(receipt['t95'])==2,'Wrong number of prompt-delete estimates')
    for key in ('value','se','t95','deleted'):
        require(np.allclose(receipt[key],expected[key],rtol=0,atol=1e-7),'Paired interval differs from image feature banks')
    return float(value),[float(x) for x in receipt['t95']]


def schedule_choice(arms,fids,selected):
    require(set(fids)=={*PASSES,'mean'} and all(set(v)==set(arms) for v in fids.values()),
            'Expected two image-FID populations and their mean')
    for a in arms:
        near(fids['mean'][a],np.mean([fids[p][a] for p in PASSES]))
    rank=sorted(arms,key=fids['mean'].__getitem__)
    require(selected==rank[0],'Winner differs from frozen two-realization search')
    return rank


def chart_session(plot,folder,rows,arms,run,binding):
    path=folder/'latency.json'
    timing=plot.read(path)
    validate_timing(timing,arms,rows,run,timing_order(rows,arms))
    require(binding==dict(latency_sha256=plot.digest(path),median_seconds=timing['median_seconds']),
            'Different held-out timing receipt')
    return path,timing


def session_lock(plot,sched,static):
    path=static/'both_selections.json'
    lock=plot.read(path)
    choices=[plot.read(r/'selection.json') for r in (sched,static)]
    require(lock==dict(static_study=plot.digest(static/'selection.json'),sibling=plot.digest(sched/'selection.json'),
                       static_winner=choices[1]['selected'],sibling_winner=choices[0]['selected']),
            'The independent studies did not bind the same two frozen choices')
    return plot.digest(path)


def read_study(plot,metrics,panel):
    static=panel==STATIC
    sched=plot.RESULTS/'sana/public_velocity_fid_v1'
    fdroot=plot.RESULTS/'sana/public_velocity_fd_fid_v1'
    root=fdroot if static else sched
    arms=list(fd.ARMS if static else ls.ARMS)
    spec=plot.read(root/'protocol.json')
    base=plot.read(sched/'protocol.json')
    require(plot.digest(root/'protocol.json')==PROTOCOLS[panel] and plot.digest(sched/'protocol.json')==PROTOCOLS[SCHEDULE]
            and spec['arms']==arms and spec.get('native_logical_projections',spec.get('native_logical_projections_per_denoiser'))==160
            and spec['settings']==dict(resolution=1024,steps=20,guidance=4.5,batch_size=1),'Changed registered image-FID protocol')
    data=cohorts(plot,spec)
    select=root/'selection.json'
    ch=plot.read(select)
    winner=ch['selected']
    gate=session_lock(plot,sched,fdroot)
    require(ch['protocol']==PROTOCOLS[panel] and winner in arms and ch['physical']==spec['physical'][winner]
            and ch['selected_head_sha256']==plot.digest(root/'selected_head.safetensors'),'Changed selected head or protocol')
    phases={}
    processes=[]
    references=set()
    embeddings=set()
    for i,p in enumerate(PASSES):
        donor=phase(plot,metrics,sched,base,p,list(ls.ARMS),data['search'])
        processes.append(set(donor['processes']))
        references.add(donor['real_matrix'])
        embeddings.add(donor['embeddings'])
        if static:
            other=phase(plot,metrics,fdroot,spec,p,['moment'],data['search'],static=True)
            proof=ch['sessions'][p]
            require((donor['completion'],other['completion'],donor['run'],other['run'],other['embeddings'])==
                    tuple(proof[k] for k in ('donor_completion','moment_completion','donor_run','moment_run','embeddings'))
                    and proof['feature_sha256']=={a:(other if a=='moment' else donor)['report']['ordinary']['feature_sha256'][a] for a in arms},
                    'Changed reused stock/static or independent moment realization')
            processes.append(set(other['processes']))
            embeddings.add(other['embeddings'])
            references.add(other['real_matrix'])
            values={a:(other if a=='moment' else donor)['fids'][a] for a in arms}
        else:
            require(ch['sessions'][i]==donor['completion'],'Changed schedule search realization')
            values=donor['fids']
        for a in arms:
            near(values[a],ch['fids'][p][a])
        phases[p]=values
    require(len(references)==len(embeddings)==1 and sum(map(len,processes))==len(set.union(*processes)),
            'Different references/embeddings or search processes reused')
    means={a:float(np.mean([phases[p][a] for p in PASSES])) for a in arms}
    for a in arms:
        near(means[a],ch['fids']['mean'][a])
    # Reproduce the producer's tie order using the sealed scores, independently checked against both realizations.
    rank=schedule_choice(arms,ch['fids'],winner)
    held=arms if static else list(dict.fromkeys(('stock',winner)))
    actual=phase(plot,metrics,root,spec,'confirm',held,data['confirm'],static=static,
                 selection=None if static else plot.digest(select),gate=gate if static else None,deletes=True)
    score=root/'confirmation.json'
    final=plot.read(score)
    end=plot.read(root/'completion.json')
    rt=actual['report']['timing']
    manifest,info=data['confirm']
    binding=dict(latency_sha256=rt['sha256'],median_seconds=rt['seconds']) if static else rt
    clock,times=chart_session(plot,actual['folder'],manifest,held,actual['run'],binding)
    require(end['status']=='measured' and final['n']==len(manifest) and end['new_confirmation_images']==len(held)*len(manifest)
            and final['selected']==winner and end.get('confirmation_sha256',end.get('confirmation'))==plot.digest(score),
            'Unsealed or mismatched confirmation endpoint')
    secs=times['median_seconds']
    actual_fid=actual['fids']
    if static:
        require(end['both_selections']==final['both_selections_sha256']==gate and final['protocol']==PROTOCOLS[panel]
                and final['process']==actual['report']['process'] and tuple(final['process']) not in set.union(*processes)
                and final['primary']=='moment_minus_static' and final['secondary']=='selected_minus_stock'
                and final['holdout_completion_sha256']==actual['completion'] and final['groups_sha256']==info['groups_sha256']
                and final['physical']==spec['physical'] and final['features']==actual['report']['ordinary']['feature_sha256']
                and final['latency']==rt==dict(seconds=secs,clock=plot.rel(clock),sha256=plot.digest(clock))
                and final['seconds']==secs and (end['new_search_images'],end['reused_search_images'])==(800,1600),
                'Changed static-head primary, clock or image evidence')
        near(final['selected_over_stock'],secs[winner]/secs['stock'])
        near(final['moment_over_static'],secs['moment']/secs['static'])
        for a in held:
            near(final['fids'][a],actual_fid[a])
        contrasts=[('moment','static'),('moment','stock'),('static','stock')]
        term=final['contrasts']
        require(final['selected_minus_stock']==(ls.confidence(0.,[0.]*10) if winner=='stock' else term[winner+'_minus_stock']),
                'Wrong selected-minus-stock contrast')
    else:
        require(end['protocol']==PROTOCOLS[panel] and end['selected']==winner and end['search_images']==2400
                and final['selection']==end['selection']==plot.digest(select) and ch['schedule']==ls.SCHEDULE[winner]
                and end['physical']==ch['physical'] and final['ordinary']==actual['report']['ordinary']
                and final['timing']==rt==dict(median_seconds=secs,latency_sha256=plot.digest(clock)),
                'Changed schedule selection, clock or image evidence')
        delta=final['selected_minus_stock']
        term={winner+'_minus_stock':dict(value=delta['full']['delta']['fid'],deleted=[d['delta']['fid'] for d in delta['leave_group_out']],
                                        se=delta['intervals']['fid']['delete_group_se'],t95=delta['intervals']['fid']['approximate_t95'])}
        near(final['speed_ratio'],secs[winner]/secs['stock'])
        require(end['promote']==final['promote']==(winner!='stock' and term[winner+'_minus_stock']['value']<0
                                                   and final['speed_ratio']<=1.05),'Changed frozen final-allocation decision')
        contrasts=[(winner,'stock')]
    intervals=[]
    for a,b in contrasts:
        key=a+'_minus_'+b
        deleted=np.array(actual['deleted'][a])-np.array(actual['deleted'][b])
        val,ci=interval(actual_fid[a]-actual_fid[b],deleted.tolist(),term[key])
        if a!=b:
            intervals.append(dict(model='sana',protocol=panel,contrast=key,candidate=a,baseline=b,primary=(a,b)==contrasts[0],
                                  difference=val,approximate_t95=ci,groups=10,source=plot.rel(score),source_sha256=plot.digest(score)))
    points=[]
    for a in rank:
        if a not in held:
            continue
        path=actual['folder']/'features'/(a+'.npz')
        sequence=[a]*20 if static else ls.SCHEDULE[a]
        arm=plot.Arm(path,actual['report']['ordinary']['feature_sha256'][a],actual_fid[a],
                     dict(samples=times['samples'][a],median_seconds=secs[a]),
                     dict(physical=spec['physical'][a],heads=sequence,search_rank=rank.index(a)+1,
                          selected=a==winner,native_projections=160,total_projections=200),[a],a,LABEL[a],STYLE[a])
        row=plot.development_row('sana',panel,arm,len(manifest),[r['id'] for r in manifest],info['manifest_sha256'],
                                 20,score,clock,select)
        points.append(dict(row,feature_path=plot.rel(path),feature_sha256=arm.feature_hash,native_projection_count=160,
                           total_projection_count=200))
    evidence=dict(panel=panel,selected=winner,search_rank=rank,search=phases,mean=ch['fids']['mean'],heldout=actual_fid,
                  seconds=secs,intervals=intervals,clock=plot.rel(clock),clock_sha256=plot.digest(clock),
                  search_manifest_sha256=data['search'][1]['manifest_sha256'],confirm_manifest_sha256=info['manifest_sha256'],
                  both_selections_sha256=gate,completion_sha256=plot.digest(root/'completion.json'),
                  score_source=plot.rel(score),selection_source=plot.rel(select),identity=winner=='stock')
    return evidence,points,intervals


def collect(plot,metrics,rows,paired,pending):
    evidence={}
    points_to_add=[]
    pairs_to_add=[]
    for panel,folder in [(SCHEDULE,'public_velocity_fid_v1'),(STATIC,'public_velocity_fd_fid_v1')]:
        root=plot.RESULTS/'sana'/folder
        if not verified(plot,root):
            pending.append(dict(model='sana',study=folder,missing=[plot.rel(root/'verified.sha256')]))
            continue
        item,points,intervals=read_study(plot,metrics,panel)
        evidence[panel]=item
        points_to_add.extend(points)
        pairs_to_add.extend(intervals)
    if len(evidence)==2:
        require(evidence[SCHEDULE]['clock']!=evidence[STATIC]['clock'] and
                evidence[SCHEDULE]['clock_sha256']!=evidence[STATIC]['clock_sha256'],'Mixed independent holdout clocks')
    rows.extend(points_to_add)
    paired.extend(pairs_to_add)
    return evidence


def markdown(evidence):
    if not evidence:
        return []
    lines=['### Released SANA output heads', '',
           'Each search realization generated 400 images with the same prompts and seeds. The arithmetic mean of their two ordinary image FIDs determined the order below. Confirmation used 400 disjoint prompts. Each denoiser call retained the release’s 160/200 native NVFP4 projections, with the physical output head traced at all 20 steps.', '']
    for panel,d in evidence.items():
        lines.extend(['#### '+TITLES[panel], '',
                      '| Head, in search order | Search FID400 A | Search FID400 B | Mean FID400 | Held-out FID400 | Median s/image |',
                      '|---|---:|---:|---:|---:|---:|'])
        for a in d['search_rank']:
            label=LABEL[a]+(' (selected)' if a==d['selected'] else '')
            fid=f"{d['heldout'][a]:.4f}" if a in d['heldout'] else '—'
            sec=f"{d['seconds'][a]:.4f}" if a in d['seconds'] else '—'
            lines.append(f"| {label} | {d['search']['search-a'][a]:.4f} | {d['search']['search-b'][a]:.4f} | {d['mean'][a]:.4f} | {fid} | {sec} |")
        lines.append('')
        if panel==STATIC:
            lines.extend(['The static comparison reused the two measured released-head and paired-LS search realizations. Each velocity-Fréchet search realization was generated in a separate process. The independent confirmation generated all three arms and timed them together. The preregistered primary comparison is velocity-Fréchet minus paired LS for every search outcome.', ''])
        elif d['identity']:
            lines.extend(['Search selected the released head. Confirmation generated and timed that one physical arm. The selected-minus-stock difference is zero by identity.', ''])
        else:
            lines.extend(['Confirmation regenerated the search winner and the released head together. The remaining search arm has no held-out measurement in this session.', ''])
        for item in d['intervals']:
            lo,hi=item['approximate_t95']
            lines.append(f"- {LABEL[item['candidate']]} minus {LABEL[item['baseline']]}{' (primary)' if item['primary'] else ''} changed held-out FID by {item['difference']:+.4f}, with a paired 95% interval [{lo:+.4f}, {hi:+.4f}] from ten category-balanced prompt-group deletions.")
        if d['intervals']:
            lines.append('')
        lines.extend([f"[Frozen search](../../{d['selection_source'].removeprefix('results/')}) · [Held-out FID](../../{d['score_source'].removeprefix('results/')}) · [Dedicated timing session](../../{d['clock'].removeprefix('results/')})", ''])
    return lines


def render(evidence,output):
    """Draw only measured ordinary confirmation points, using separate axes for distinct native sessions."""
    if not evidence:
        return []
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    panels=[p for p in TITLES if p in evidence]
    fig,axes=plt.subplots(1,len(panels),figsize=(5.2*len(panels),3.9),squeeze=False,constrained_layout=True)
    palette={'stock':'#414954','static':'#276997','late':'#22745f','moment':'#ad562c'}
    shapes={'stock':'s','static':'o','late':'^','moment':'D'}
    for ax,panel in zip(axes[0],panels,strict=True):
        d=evidence[panel]
        for a in d['search_rank']:
            if a not in d['heldout']:
                continue
            name=LABEL[a]+(' (selected)' if a==d['selected'] else '')
            ax.scatter(d['seconds'][a],d['heldout'][a],s=62,marker=shapes[a],color=palette[a],
                       edgecolor='white',linewidth=.7,label=name,zorder=3)
        ax.set_title(TITLES[panel])
        ax.set_xlabel('Median latency (s/image)')
        ax.set_ylabel('Held-out image FID400')
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.ticklabel_format(useOffset=False)
        ax.margins(.18,.20)
        ax.grid(alpha=.2)
        ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.2),fontsize=8)
    output.mkdir(parents=True,exist_ok=True)
    paths=[output/('sana_public_heads_fid_latency.'+suffix) for suffix in ('png','pdf')]
    try:
        for path in paths:
            fig.savefig(path,dpi=180)
    finally:
        plt.close(fig)
    return paths
