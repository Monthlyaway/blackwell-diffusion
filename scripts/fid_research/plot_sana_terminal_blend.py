"""Expose the verified native/BF16 terminal-blend holdout in its own MJHQ400 panel."""
from plot_sana_cfg_image import INTERACTION, PAIRS, scored_table
from plot_sana_public import verified
from plot_sana_public_heads import chart_session
import sana_blend_image_holdout as hold

PANEL = 'sana_terminal_blend400'
TITLE = 'SANA · terminal velocity blend and precision'
PLAN = '1f31e7a53bc46afc510ea10adfa26c5288515bbf6176ec15e39f50c75775d6a9'
ARMS = hold.cfg.CONFIRM


def collect(plot, metrics, points, paired, pending):
    root = plot.RESULTS/'sana'/hold.OUT.name
    plan = root/'holdout_protocol.json'
    if not plan.is_file():
        return None
    if not verified(plot,root):
        pending.append(dict(model='sana',study=root.name,missing=[plot.rel(root/'verified.sha256')]))
        return None
    spec = plot.read(plan)
    require, verify = hold.require, hold.head.verify_numbers
    require(plot.digest(plan)==PLAN and spec['alphas']==hold.ALPHAS and
            (spec['native_projections'],spec['total_projections'])==(160,200), 'Changed terminal blend registration')
    selection, source = root/'selection.json', root/'confirmation.json'
    end, report = plot.read(root/'completion.json'), plot.read(source)
    # Verify the chooser using only its two sealed native search receipts.
    choice, earlier = hold.chosen(spec)
    roles = hold.roles_for(choice['nonstock_alpha'])
    folder = root/'confirm'
    ex_file = folder/'execution.json'
    ex = plot.read(ex_file)
    source_id = plot.digest(selection)
    ordinary = report['ordinary']
    require(end['status']=='measured' and end['n']==report['n']==ordinary['n']==400 and end['new_confirmation_images']==1600
            and end['confirmation']==plot.digest(source) and end['selection']==report['selection']==ex['selection']==source_id
            and report['protocol']==ex['protocol']==PLAN and ex['search_protocol']==choice['protocol_sha256']
            and ex['roles']==report['roles']=={a:list(v) for a,v in roles.items()}
            and all(choice[k]==report[k] for k in ('winner','nonstock','winner_alpha','nonstock_alpha'))
            and spec['confirm']==ex['panel'] and report['execution_sha256']==ordinary['run']==plot.digest(ex_file)
            and ex['order_sha256']==ordinary['order_sha256']==spec['order_sha256'] and ex['scorer']==spec['scorer']
            and set(ordinary['feature_sha256'])=={*ARMS,'reference'}, 'Changed holdout execution, deployment or cohort')
    traces = report['calls']
    require(traces['n']==1600 and traces['traces']=={a:hold.deploy.expected_trace(spec,r) for a,r in roles.items()}
            and traces['processes'] and set(map(tuple,earlier)).isdisjoint(map(tuple,traces['processes'])),
            'Different actual solver behavior or reused search process')
    manifest = root.parent/'public_cfg_image_fid_v1/confirm400.json'
    rows = plot.read(manifest)
    ids = [r['id'] for r in rows]
    require(len(set(ids))==len(rows)==400 and plot.digest(manifest)==spec['confirm']['manifest_sha256']
            and hold.objhash(rows)==spec['confirm']['ordered_rows_sha256']
            and hold.objhash(hold.head.orders(rows,ARMS,'masked-kv/confirm'))==spec['order_sha256'], 'Changed MJHQ400 rows or order')
    clock,times = chart_session(plot,folder,rows,ARMS,ordinary['run'],
                                dict(median_seconds=report['median_seconds'], latency_sha256=report['latency_sha256']))
    require(end['latency']==plot.digest(clock), 'Changed deployment clock')
    seconds = times['median_seconds']
    verify(report['timing_ratio'],{b:seconds[b+'_selected']/seconds[b+'_stock'] for b in ('native','bf16')})
    verify(report['native_speedup'],{s:seconds['bf16_'+s]/seconds['native_'+s] for s in ('stock','selected')})
    table = scored_table(plot,metrics,folder,rows,spec,ordinary)
    verify(table[0],report['fids'])
    verify(table[0],report['independent_fid'])
    verify(table[0],{a:ordinary['scores'][a]['fid'] for a in ARMS})
    verify(table[1:],report['deleted_scores'])
    absolute = {a:hold.cfg.contrast(table,{a:1}) for a in ARMS}
    verify(absolute,report['fid_sensitivity'])
    effects = {k:hold.cfg.contrast(table,{a:1,b:-1}) for k,(a,b) in PAIRS.items()}
    effects[INTERACTION] = hold.cfg.contrast(table,dict(native_selected=1,native_stock=-1,bf16_selected=-1,bf16_stock=1))
    verify(effects,report['contrasts'])
    winner_effect = effects['native_selected_minus_stock'] if choice['winner']!='stock' else hold.head.confidence(0.,[0.]*10)
    verify(winner_effect,report['native_winner_minus_stock'])
    for a,(b,alpha) in roles.items():
        path = folder/'features'/(a+'.npz')
        precision = 'NVFP4' if b=='native' else 'BF16'
        coverage = spec['native_projections'] if b=='native' else 0
        label = f"{precision} · "+('stock' if alpha==0 else f"α={alpha:g}")
        styles = dict(native_stock='official',native_selected='gain',bf16_stock='bf16',bf16_selected='other')
        params = dict(backend=b,alpha=alpha,native_projections=coverage,total_projections=spec['total_projections'],
                      reference_sha256=ordinary['feature_sha256']['reference'],physical=traces['traces'][a]['transformer_sha256'])
        timing = dict(samples=times['samples'][a],median_seconds=seconds[a])
        arm = plot.Arm(path,ordinary['feature_sha256'][a],table[0][a],timing,params,[a],a,label,styles[a])
        row = plot.development_row('sana',PANEL,arm,len(rows),ids,plot.digest(manifest),spec['settings']['steps'],source,clock,selection)
        lo, hi = absolute[a]['t95']
        points.append(dict(row,feature_path=plot.rel(path),feature_sha256=arm.feature_hash,fid_t95_lo=lo,fid_t95_hi=hi,
                           native_projection_count=coverage,total_projection_count=spec['total_projections'],
                           speedup_vs_bf16=seconds['bf16_'+a.split('_')[1]]/seconds[a]))
    names = dict(PAIRS,quantization_interaction=('NVFP4 terminal blend effect','BF16 terminal blend effect'),
                 native_winner_minus_stock=('native_stock' if choice['winner']=='stock' else 'native_selected','native_stock'))
    for key, stat in dict(effects,native_winner_minus_stock=winner_effect).items():
        a,b = names[key]
        paired.append(dict(model='sana',protocol=PANEL,contrast=key,candidate=a,baseline=b,primary=key==INTERACTION,
                           difference=stat['value'],approximate_t95=stat['t95'],groups=10,
                           source=plot.rel(source),source_sha256=plot.digest(source)))
    return dict(winner=choice['winner_alpha'], nonstock=choice['nonstock_alpha'], fids=table[0], seconds=seconds,
                effect=effects['native_selected_minus_stock'], interaction=effects[INTERACTION])


def markdown(report):
    if report is None:
        return []
    lines = ['', '## SANA terminal velocity selection', '',
             f"Two direct MJHQ FID400 search passes selected α={report['winner']:g} overall and α={report['nonstock']:g} among four nonzero coefficients. "
             "Each search pass used one native 20-step trajectory per prompt to produce five terminal-policy images. "
             "The four deployments below each generated fresh images on 400 disjoint prompts using constant CFG 4.5 and 20 complete model calls.", '',
             '| Deployment | FID400 | Median seconds/image |','|---|---:|---:|']
    for a in ARMS:
        b,s=a.split('_')
        label=('NVFP4' if b=='native' else 'BF16') + (' stock' if s=='stock' else f" α={report['nonstock']:g}")
        lines.append(f"| {label} | {report['fids'][a]:.4f} | {report['seconds'][a]:.4f} |")
    for key,title in [('effect','Native blend minus stock'),('interaction','Native effect minus BF16 effect')]:
        stat=report[key]
        lines.extend(['',f"{title} measured {stat['value']:+.4f} FID400 with a paired 95% prompt-deletion interval [{stat['t95'][0]:+.4f}, {stat['t95'][1]:+.4f}]."])
    return lines
