"""Read the verified public SANA guidance-schedule factorial study for the deployment report."""
import numpy as np

from compare_flux_supervisors import read_feature
from plot_sana_public import verified
from plot_sana_public_heads import chart_session, schedule_choice
import sana_cfg_image_fid as cfg

PANEL = 'sana_cfg_factorial400'
TITLE = 'SANA · precision and CFG schedule'
SPEC_SHA = '877563311c8b02a2ba633ca2a17261cd89b4b7a0706015b5811388fc6ed67e05'
NAMES = {cfg.STOCK:'constant 4.5',cfg.MSE:'velocity-MSE schedule',cfg.FD:'velocity-Fréchet schedule'}
PAIRS = {'native_selected_minus_stock':('native_selected','native_stock'),
         'bf16_selected_minus_stock':('bf16_selected','bf16_stock'),
         'native_minus_bf16_stock':('native_stock','bf16_stock'),
         'native_minus_bf16_selected':('native_selected','bf16_selected')}
INTERACTION = 'quantization_interaction'


def checked_selection(plot,root,donor,spec,choice):
    verify=cfg.donor.verify_numbers
    fids=choice['fids']
    rank=schedule_choice(cfg.CANDIDATES,fids,choice['winner'])
    focus=min(cfg.CANDIDATES[1:],key=fids['mean'].__getitem__)
    cfg.require(choice['nonstock']==focus and choice['protocol']==plot.digest(root/'protocol.json')
                and choice['source_fit']==spec['fit_sha256']==cfg.FIT and choice['groups_sha256']==spec['search']['groups_sha256']
                and choice['winner_schedule']==spec['schedules'][rank[0]] and choice['nonstock_schedule']==spec['schedules'][focus]
                and (choice['prompt_count'],choice['new_images'],choice['inherited_images'])==(400,1600,800),
                'Unmatched frozen image-FID schedule or search allocation')
    processes=set()
    for p in cfg.PASSES:
        fresh=root/p/'completion.json'
        old=donor/p/'completion.json'
        fr,orig=plot.read(fresh),plot.read(old)
        new_exec=plot.read(fresh.with_name('execution.json'))
        donor_exec=plot.read(old.with_name('execution.json'))
        proof=choice['sessions'][p]
        expected=proof['donor']
        cfg.require((proof['fresh'],proof['fresh_run'],proof['features'],proof['fresh_processes'])==
                    (plot.digest(fresh),fr['run'],fr['ordinary']['feature_sha256'],fr['calls']['processes'])
                    and (expected['completion'],expected['run'],expected['embeddings'],expected['processes'])==
                    (plot.digest(old),orig['run'],fr['embeddings'],orig['calls']['processes'])
                    and plot.digest(fresh.with_name('execution.json'))==fr['ordinary']['run']==fr['run']
                    and plot.digest(old.with_name('execution.json'))==orig['ordinary']['run']==orig['run']
                    and new_exec['stage']==donor_exec['stage']==p and new_exec['protocol']==choice['protocol']
                    and new_exec['selection'] is None and donor_exec['selection'] is None
                    and new_exec['embeddings']==donor_exec['embeddings_sha256']==fr['embeddings']
                    and new_exec['roles']=={a:list(role) for a,role in cfg.roles_for(p).items()}
                    and new_exec['order_sha256']==fr['ordinary']['order_sha256']==spec['order_hashes'][p]
                    and new_exec['real_images']==spec['search']['references_sha256']
                    and donor_exec['cohort']==spec['search'] and donor_exec['protocol_sha256']==spec['donor_protocol']
                    and expected['feature_sha256']=={a:orig['ordinary']['feature_sha256'][a] for a in ('reference',cfg.STOCK)}
                    and spec['donor_protocol']==plot.digest(donor/'protocol.json')==cfg.DONOR,
                    'Changed donor stock or fresh search session')
        observed={a:(orig if a==cfg.STOCK else fr)['ordinary']['scores'][a]['fid'] for a in cfg.CANDIDATES}
        verify(expected['fid'],observed[cfg.STOCK])
        verify(observed,fids[p])
        for group in (fr['calls']['processes'],orig['calls']['processes']):
            identities={tuple(k) for k in group}
            cfg.require(identities and not processes.intersection(identities),'Search reused a generator process')
            processes.update(identities)
    return rank,focus,processes


def scored_table(plot,metrics,folder,manifest,spec,ordinary):
    info=spec['confirm']
    labels=cfg.study.groups(manifest)
    cfg.require(info['groups_sha256']==cfg.objhash(labels.tolist()),'Different category-balanced delete groups')
    mats={}
    for arm in ['reference',*cfg.CONFIRM]:
        path=folder/'features'/(arm+'.npz')
        sha=ordinary['feature_sha256'][arm]
        features,meta=read_feature(path,manifest,sha,dict(spec['scorer'],source=arm,run=ordinary['run'],
                                    ordered_receipts_sha256=ordinary['ordered_receipts_sha256']))
        cfg.require(features.dtype==np.float32 and len(meta['image_hashes'])==len(manifest),'Wrong image feature source')
        if arm=='reference':
            cfg.require(cfg.objhash(meta['image_hashes'])==info['references_sha256'],'Changed MJHQ reference bytes')
        mats[arm]=(sha,features)
    table=[]
    for omitted in [None,*range(10)]:
        banks=mats if omitted is None else {
            a:(f'{sha}/{info["groups_sha256"]}/drop-{omitted}',x[labels!=omitted]) for a,(sha,x) in mats.items()}
        table.append({a:metrics.fid(banks[a],banks['reference']) for a in cfg.CONFIRM})
    return table


def collect(plot,metrics,rows,paired,pending):
    root=plot.RESULTS/'sana/public_cfg_image_fid_v1'
    if not verified(plot,root):
        pending.append(dict(model='sana',study=root.name,missing=[plot.rel(root/'verified.sha256')]))
        return None
    folder=root/'confirm'
    donor=plot.RESULTS/'sana/public_velocity_fid_v1'
    plan=root/'protocol.json'
    spath=root/'selection.json'
    score=root/'confirmation.json'
    receipt=folder/'completion.json'
    stage,choice,spec,report,end=[plot.read(p) for p in (receipt,spath,plan,score,root/'completion.json')]
    manifest_file=root/'confirm400.json'
    manifest=plot.read(manifest_file)
    info=spec['confirm']
    wanted=plot.digest(plan)
    n=len(manifest)
    require=cfg.require
    require(wanted==SPEC_SHA and end['status']=='measured' and report['n']==end['n']==n==400
            and end['new_confirmation_images']==4*n and (end['new_search_images'],end['inherited_search_images'])==(1600,800)
            and end['confirmation_sha256']==plot.digest(score) and report['confirm_completion']==plot.digest(receipt)
            and end['selection']==report['selection']==plot.digest(spath) and report['protocol']==wanted
            and info['manifest_sha256']==plot.digest(manifest_file) and info['ordered_rows_sha256']==cfg.objhash(manifest)
            and len({r['id'] for r in manifest})==n and spec['native_projections']==160 and spec['total_projections']==200,
            'Changed sealed CFG factorial cohort, selection or physical scope')
    search=plot.ROOT/spec['search']['manifest']
    train=plot.read(search)
    require(plot.digest(search)==spec['search']['manifest_sha256'] and cfg.objhash(train)==spec['search']['ordered_rows_sha256']
            and len(train)==400 and not {r['id'] for r in train}.intersection(r['id'] for r in manifest),
            'Search and held-out rows differ from registered disjoint panels')
    rank,focus,old=checked_selection(plot,root,donor,spec,choice)
    roles={a:list(v) for a,v in cfg.roles_for('confirm',focus).items()}
    ex=plot.read(folder/'execution.json')
    run=plot.digest(folder/'execution.json')
    ordinary=stage['ordinary']
    require(roles==ex['roles']==report['roles'] and ex['arms']==list(cfg.CONFIRM) and ex['protocol']==wanted
            and ex['stage']=='confirm' and ex['selection']==plot.digest(spath) and ex['real_images']==info['references_sha256']
            and ex['scorer']==spec['scorer'] and ex['ordered_rows']==info['ordered_rows_sha256']
            and ex['embeddings']==report['embeddings']==stage['embeddings'] and ex['order_sha256']==ordinary['order_sha256']
            and ex['order_sha256']==cfg.objhash(cfg.donor.orders(manifest,list(cfg.CONFIRM),'masked-kv/confirm'))
            and ordinary['n']==n and stage['run']==ordinary['run']==run and report['observed_calls']==stage['calls']
            and stage['calls']['n']==4*n and stage['calls']['processes'] and not old.intersection(map(tuple,stage['calls']['processes']))
            and report['confirmed_nonstock']==end['nonstock']==focus and report['global_winner']==end['winner']==rank[0]
            and report['groups_sha256']==info['groups_sha256'] and report['features']==ordinary['feature_sha256']
            and set(ordinary['feature_sha256'])=={'reference',*cfg.CONFIRM} and report['primary']==INTERACTION,
            'Changed held-out native/BF16 execution or frozen schedule')
    clock,times=chart_session(plot,folder,manifest,list(cfg.CONFIRM),run,stage['timing'])
    require(report['timing']==stage['timing'] and end['latency_sha256']==plot.digest(clock),'Changed dedicated 2×2 timing session')
    table=scored_table(plot,metrics,folder,manifest,spec,ordinary)
    verify=cfg.donor.verify_numbers
    verify(report['fids'],table[0])
    verify({a:ordinary['scores'][a]['fid'] for a in cfg.CONFIRM},table[0])
    verify(report['deleted_scores'],table[1:])
    verify(report['fid_sensitivity'],{a:cfg.contrast(table,{a:1}) for a in cfg.CONFIRM})
    weights={k:{a:1,b:-1} for k,(a,b) in PAIRS.items()}
    weights[INTERACTION]=dict(native_selected=1,native_stock=-1,bf16_selected=-1,bf16_stock=1)
    contrasts={k:cfg.contrast(table,w) for k,w in weights.items()}
    verify(report['contrasts'],contrasts)
    verify(report['native_speedup'],{k:times['median_seconds']['bf16_'+k]/times['median_seconds']['native_'+k] for k in ('stock','selected')})
    built=[]
    for a,(backend,schedule) in roles.items():
        path=folder/'features'/(a+'.npz')
        label=('NVFP4' if backend=='native' else 'BF16')+(' · 4.5' if schedule==cfg.STOCK else ' · frozen CFG')
        style={'native_stock':'official','native_selected':'gain','bf16_stock':'bf16','bf16_selected':'other'}[a]
        native=160 if backend=='native' else 0
        physical=spec['stock_transformer'] if backend=='native' else spec['bf16_transformer']['weights_sha256']
        arm=plot.Arm(path,ordinary['feature_sha256'][a],table[0][a],dict(samples=times['samples'][a],median_seconds=times['median_seconds'][a]),
                     dict(physical=physical,backend=backend,schedule=schedule,cfg_steps=spec['schedules'][schedule],
                          native_projections=native,total_projections=200),[a],a,label,style)
        row=plot.development_row('sana',PANEL,arm,n,[r['id'] for r in manifest],info['manifest_sha256'],20,score,clock,spath)
        speedup=times['median_seconds']['bf16_'+a.split('_')[1]]/row['seconds']
        built.append(dict(row,feature_path=plot.rel(path),feature_sha256=arm.feature_hash,native_projection_count=native,
                          total_projection_count=200,speedup_vs_bf16=speedup))
    pairs=[]
    for k,stat in contrasts.items():
        a,b=PAIRS.get(k,('NVFP4 schedule effect','BF16 schedule effect'))
        pairs.append(dict(protocol=PANEL,model='sana',candidate=a,baseline=b,primary=k==INTERACTION,contrast=k,
                          difference=stat['value'],approximate_t95=stat['t95'],groups=10,source=plot.rel(score),source_sha256=plot.digest(score)))
    rows.extend(built)
    paired.extend(pairs)
    return dict(global_winner=rank[0],confirmed_nonstock=focus,search_rank=rank,search_fids=choice['fids'],
                fids=report['fids'],fid_sensitivity=report['fid_sensitivity'],contrasts=contrasts,median_seconds=times['median_seconds'],
                speedup=report['native_speedup'],source=plot.rel(score),timing_source=plot.rel(clock))


def markdown(evidence):
    if not evidence:
        return []
    e=evidence
    lines=['### SANA guidance schedule and quantization', '',
           f"Two search realizations used the same 400 MJHQ prompts and seeds. Mean image FID selected {NAMES[e['global_winner']]} overall. The best nonconstant candidate was the {NAMES[e['confirmed_nonstock']]}. All four held-out arms compared this frozen schedule with constant CFG 4.5 on 400 disjoint MJHQ prompt/reference-JPEG pairs.", '',
           '| Search schedule | FID400 A | FID400 B | Mean FID400 |',
           '|---|---:|---:|---:|']
    for a in e['search_rank']:
        v=e['search_fids']
        lines.append(f"| {NAMES[a]} | {v['search-a'][a]:.4f} | {v['search-b'][a]:.4f} | {v['mean'][a]:.4f} |")
    lines.extend(['', 'The two stock search realizations came from the earlier output-head study and used its passive observer. Each fresh search process generated both nonconstant candidates, so their comparison shared the same session. Comparisons with stock also include between-session variation. Confirmation regenerated every arm and timed all four in one dedicated 3-warmup, 10-call session.', '',
                  '| Held-out precision and schedule | MJHQ FID400 | 95% prompt-deletion interval | Median s/image |',
                  '|---|---:|---:|---:|'])
    for a in cfg.CONFIRM:
        precision,schedule=a.split('_',1)
        name='Released NVFP4' if precision=='native' else 'Full BF16'
        lo,hi=e['fid_sensitivity'][a]['t95']
        lines.append(f"| {name}, {NAMES[cfg.STOCK if schedule=='stock' else e['confirmed_nonstock']]} | {e['fids'][a]:.4f} | [{lo:.4f}, {hi:.4f}] | {e['median_seconds'][a]:.4f} |")
    titles={INTERACTION:'NVFP4 schedule change minus BF16 schedule change (primary)',
            'native_selected_minus_stock':'Frozen minus constant CFG on NVFP4','bf16_selected_minus_stock':'Frozen minus constant CFG on BF16',
            'native_minus_bf16_stock':'NVFP4 minus BF16 at constant CFG','native_minus_bf16_selected':'NVFP4 minus BF16 at frozen CFG'}
    lines.extend(['','| Paired contrast | ΔFID400 | 95% prompt-deletion interval |','|---|---:|---:|'])
    for k,title in titles.items():
        item=e['contrasts'][k]
        lo,hi=item['t95']
        lines.append(f"| {title} | {item['value']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    lines.extend(['',f"A negative interaction means the frozen-minus-constant FID change was lower on NVFP4 than on BF16. For each of ten deletions, one category-balanced group was omitted from every image bank and the MJHQ reference bank. [Measured contrasts](../../{e['source'].removeprefix('results/')}) · [Timing](../../{e['timing_source'].removeprefix('results/')})",''])
    return lines
