"""Draw one ordinary-deployment FID / latency panel per model from verified measurement rows."""
import csv
import json
from collections import Counter
from io import StringIO
from math import isclose
from pathlib import Path

import matplotlib.pyplot as plt

from atomic_metadata import atomic_write_text
from plot_sana_head_common import SERIES as SANA_FINALISTS, linked_arms

# Choose the study by protocol, independent of its measured FID and latency.
STUDIES = {
    'pixart': ('pixart_coordinate5000','pixart_reference_choice5000','pixart_line5000','pixart_physical5000','pixart_trajectory5000','pixart_masked_kv5000','fresh_final5000','unified_native5000','pixart_joint400','pixart_coordinate400','pixart_reference_choice400','pixart_pooled400','pixart_line400','pixart_local_secant400','pixart_poll400','pixart_secant400','pixart_trajectory400','pixart_masked_kv800','pixart_scope_baselines400','pixart_fid_kid400_ordinary','shrunk800'),
    'sana': ('sana_public5000','sana_depth5000','sana_masked_kv5000','fresh_final5000','unified_native5000','sana_public400','sana_depth400','sana_joint400','sana_radius2000','verification','sana_scope400','sana_centered_k400','sana_masked_kv400','sana_large_real256','sana_cfg_factorial400','sana_official_int4_400'),
    'flux': ('flux_schnell_context5000','flux_terminal5000','fresh_final5000','unified_native5000','flux_expected_fid2000','flux_context2000','flux_terminal400','verification','confirmation'),
    'flux_dev': ('flux_dev_v_row5000','flux_dev_floor5000','flux_dev_pooled5000','fresh_final5000','unified_native5000',
                 'flux_dev_v_row256','flux_dev_floor256','flux_dev_pooled256','confirmation'),
}
NAMES = {'pixart':'PixArt-Σ','sana':'SANA-1.6B','flux':'FLUX.1-schnell','flux_dev':'FLUX.1-dev'}


def panel_rows(rows, model):
    for protocol in STUDIES[model]:
        if model=='flux_dev' and protocol in ('flux_dev_v_row5000','flux_dev_v_row256'):
            from plot_flux_dev_physical import physical_panels
            selected=physical_panels(rows,5000 if protocol.endswith('5000') else 256)
            if selected:
                return selected
        if protocol in ('flux_dev_floor5000','flux_dev_floor256','flux_dev_v_row5000','flux_dev_v_row256'):
            continue
        panel = [r for r in rows if r['model']==model and r['protocol']==protocol]
        if panel:
            if protocol in ('sana_cfg_factorial400','sana_official_int4_400'):
                arms = ({'native_stock','native_selected','bf16_stock','bf16_selected'} if protocol=='sana_cfg_factorial400'
                        else {'official_int4','public_nvfp4'})
                if ({r['method'] for r in panel}!=arms or len(panel)!=len(arms) or
                        len({(r['score_sha256'],r['timing_sha256'],r['timing_source']) for r in panel})!=1 or
                        any((r['count'],r['steps'],r['resolution'],r['calls'])!=(400,20,1024,10) for r in panel)):
                    raise ValueError('Incomplete matched SANA arms or mixed timing sessions')
            if protocol == 'sana_public5000':
                rebuilt = [r for r in rows if r['model']==model and r['protocol']=='sana_exact_bias5000']
                if ('stock' not in {r['method'] for r in panel} or len(panel) not in (1,2)
                        or len({r['score_sha256'] for r in panel}) != 1 or len({r['timing_sha256'] for r in panel}) != 1
                        or (rebuilt and (len(panel)!=1 or len(rebuilt)!=2 or {r['method'] for r in rebuilt}!={'zero','half'}
                                         or len({r['score_sha256'] for r in rebuilt})!=1 or len({r['timing_sha256'] for r in rebuilt})!=1
                                         or rebuilt[0]['timing_sha256']==panel[0]['timing_sha256']))):
                    raise ValueError('Missing released or same-backend rebuilt SANA measurement')
                panel = [dict(r, common_timing_session='T1',source_protocol=protocol) for r in panel]
                panel.extend(dict(r,common_timing_session='T2',source_protocol=r['protocol']) for r in rebuilt)
                for study in SANA_FINALISTS:
                    points=linked_arms(rows,study)
                    if points:
                        tag=f"T{1+len({r['common_timing_session'] for r in panel})}"
                        panel.extend(dict(r,method=study+'/'+r['method'],common_timing_session=tag,
                                          source_protocol=study) for r in points.values())
                if any((r['count'],r['steps'],r['resolution'],r['calls'])!=(5000,20,1024,10) for r in panel):
                    raise ValueError('Unmatched SANA final cohort or clock')
            if protocol == 'sana_public400':
                from plot_sana_public import DISPLAY
                if (len(panel)!=len(DISPLAY) or {r['method'] for r in panel}!=set(DISPLAY)
                        or len({(r['score_sha256'],r['timing_sha256'],r['timing_source']) for r in panel})!=1
                        or any((r['count'],r['steps'],r['resolution'],r['calls'],r['native_projection_count'],r['total_projection_count'])
                               !=(400,20,1024,10,DISPLAY[r['method']][2],200) for r in panel)):
                    raise ValueError('Incomplete released SANA comparison or mixed clock')
                rebuilt = [r for r in rows if r['model'] == model and r['protocol'] == 'sana_exact_bias400']
                if rebuilt:
                    if (len(rebuilt) != 2 or {r['method'] for r in rebuilt} != {'zero', 'half'}
                            or len({(r['score_sha256'], r['timing_sha256']) for r in rebuilt}) != 1
                            or any((r['calls'],r['native_projection_count'],r['total_projection_count']) != (10,160,200)
                                   for r in rebuilt) or rebuilt[0]['timing_sha256'] == panel[0]['timing_sha256']):
                        raise ValueError('Incomplete rebuilt SANA comparison or mixed clock')
                    panel = [dict(r, common_timing_session='T1') for r in panel]
                    panel.extend(dict(r, common_timing_session='T2') for r in rebuilt)
            if protocol in ('flux_schnell_context5000','flux_expected_fid2000'):
                count = 5000 if protocol=='flux_schnell_context5000' else 2000
                policies = {'adaptive'} if count==5000 else {'live','old_t5'}
                arms = {'unit','challenger','official',*policies}
                if len(panel)!=len(arms) or {r['method'] for r in panel}!=arms:
                    raise ValueError('Missing ordinary schnell policy arms')
                local_clocks={(r['timing_source'],r['timing_sha256']) for r in panel if r['method']!='official'}
                release=next(r for r in panel if r['method']=='official')
                if (len(local_clocks)!=1 or (release['timing_source'],release['timing_sha256']) in local_clocks
                        or len({r['score_sha256'] for r in panel})!=1
                        or any((r['count'],r['steps'],r['resolution'],r['calls'])!=(count,4,1024,10) for r in panel)):
                    raise ValueError('Changed ordinary schnell policy cohort or clock')
                panel=[dict(r,source_protocol=protocol,common_timing_session='T2' if r['method']=='official' else 'T1') for r in panel]
            if protocol in ('flux_terminal400','flux_terminal5000'):
                count = 5000 if protocol == 'flux_terminal5000' else 400
                roles = {'unit', 'terminal', 'static', 'official'}
                if len(panel) < len(roles):
                    continue
                if (len(panel) != len(roles) or {r['method'] for r in panel} != roles
                        or {(r['count'], r['steps'], r['resolution'], r['calls']) for r in panel} != {(count,4,1024,10)}
                        or len({json.loads(r['parameters_json'])['physical'] for r in panel}) != len(roles)
                        or len({(r['timing_sha256'], r['selection_sha256'], r['score_sha256']) for r in panel}) != 1):
                    raise ValueError('Incomplete or mismatched ordinary FLUX terminal deployments')
            if (model,protocol) == ('flux_dev','flux_dev_pooled256'):
                from plot_flux_dev_bf16_256 import shared_rows
                panel=shared_rows(rows,model,protocol,panel)
            if (model,protocol)==('flux','confirmation'):
                from plot_flux_lite_public import include_on_confirmation
                panel=include_on_confirmation(panel,rows)
            signatures = {(r['count'],r['quality_manifest_sha256'],r['ids_sha256'],r['steps'],r['resolution']) for r in panel}
            if (len(signatures)!=1 or any(r['calls']<1 or min(r['seconds'],r['fid'])<=0 for r in panel)
                    or len({r['method'] for r in panel})!=len(panel)):
                raise ValueError(f'Incompatible deployment results for {model} {protocol}')
            if protocol=='pixart_physical5000':
                source=next((r.get('main_prior_full') for r in panel if r.get('main_prior_full')),None)
                if source:
                    old=[r for r in rows if r['model']==model and r['protocol']=='pixart_trajectory5000' and
                         all(r[k]==v for k,v in source.items())]
                    if len(old)!=1 or (old[0]['count'],old[0]['quality_manifest_sha256'],old[0]['ids_sha256'],
                                       old[0]['steps'],old[0]['resolution']) not in signatures:
                        raise ValueError('Mismatched prior full-STE deployment comparator')
                    panel.append(dict(old[0],label='Full STE (prior timing)'))
            return panel
    return []


def draw_dev_pairs(fig,slot,panel,styles,paired,columns):
    """Each native dev trial keeps its control and its own FID and timing axes."""
    from plot_flux_dev_physical import paired_for
    ds=paired_for(panel,paired)
    grid=slot.subgridspec(len(ds),2,width_ratios=[1.12,1.1],hspace=.92,wspace=.18)
    for i,d in enumerate(ds):
        points=[r for r in panel if r['protocol']==d['protocol']]
        ax=fig.add_subplot(grid[i,0]); legend=fig.add_subplot(grid[i,1]); legend.axis('off')
        ax.set_title('FLUX.1-dev · '+points[0]['trial_kind'],loc='left',fontsize=11,fontweight='bold',pad=4)
        ax.set_ylabel(f"FID · {points[0]['count']:,}",fontsize=8)
        if i==len(ds)-1:
            ax.set_xlabel('Median seconds per image',fontsize=8)
        ax.tick_params(labelsize=7)
        ax.ticklabel_format(style='plain',useOffset=False)
        ax.grid(True,alpha=.21,linewidth=.7)
        ax.margins(x=.16,y=.24)
        for j,r in enumerate(points):
            color,mark=styles[r['style']]
            ax.plot([r['min_seconds'],r['max_seconds']],[r['fid']]*2,color=color,alpha=.60,lw=1.2)
            ax.scatter(r['seconds'],r['fid'],color=color,marker=mark,s=48,edgecolors='white',linewidths=.5,zorder=3)
            y=.86-.31*j
            legend.scatter(.04,y,color=color,marker=mark,s=28,transform=legend.transAxes)
            legend.text(.11,y,r['label'],fontsize=8,va='center',transform=legend.transAxes)
            legend.text(.11,y-.14,f"{r['fid']:.3f} FID · {r['seconds']:.3f} s",fontsize=7.2,
                        va='center',color='#475965',transform=legend.transAxes)
        lo,hi=d['approximate_t95']
        legend.text(.01,.15,f"ΔFID {d['difference']:+.2f}  [{lo:+.2f}, {hi:+.2f}]",fontsize=7.3,transform=legend.transAxes)
        legend.text(.01,-.02,'vs paired official · 95% interval',fontsize=6.7,color='#475965',transform=legend.transAxes)
        columns[('flux_dev',d['protocol'],'selected')]=dict(selected_minus_unit_fid=d['difference'],paired_t95_lo=lo,paired_t95_hi=hi)


def draw(rows, output, styles, timing_only=(), paired=(), common_updates=None):
    output=Path(output)
    height=8.2
    if common_updates is not None:
        count=Counter(r['model'] for r in rows if r.get('common_timing_session'))
        height+=.5*max(0,max(count.values(),default=0)-6)
    fig=plt.figure(figsize=(12.4,height),facecolor='white')
    grid=fig.add_gridspec(2,2,left=.075,right=.975,bottom=.10,top=.875,wspace=.27,hspace=.44)
    selected=[]
    paired_columns={}
    for i,model in enumerate(STUDIES):
        panel=panel_rows(rows,model)
        selected.extend(panel)
        if panel and model=='flux_dev' and panel[0].get('trial_kind') and panel[0]['protocol']!='unified_native5000':
            draw_dev_pairs(fig,grid[i//2,i%2],panel,styles,paired,paired_columns)
            continue
        inner=grid[i//2,i%2].subgridspec(1,2,width_ratios=[1.05,1],wspace=.09)
        ax=fig.add_subplot(inner[0,0])
        lab=fig.add_subplot(inner[0,1])
        lab.axis('off')
        ax.set_title(NAMES[model],loc='left',fontsize=14,fontweight='bold',pad=8)
        if not panel:
            ax.axis('off')
            ax.text(.02,.52,'Independent FID pending',transform=ax.transAxes,fontsize=10,color='#52616b')
            continue
        count,steps=panel[0]['count'],panel[0]['steps']
        ax.set_ylabel(f'FID · {count:,} images',fontsize=9)
        ax.set_xlabel('Median seconds per image',fontsize=9)
        ax.grid(True,alpha=.21,linewidth=.7)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8)
        ax.ticklabel_format(style='plain',useOffset=False)
        left=min(r['min_seconds'] for r in panel)
        right=max(r['max_seconds'] for r in panel)
        xpad=max(.12*(right-left),.003*left)
        ax.set_xlim(max(0.,left-xpad),right+xpad)
        ymin=min(r.get('fid_t95_lo',r['fid']) for r in panel)
        ymax=max(r.get('fid_t95_hi',r['fid']) for r in panel)
        ypad=max(.12*(ymax-ymin),.08)
        ax.set_ylim(ymin-ypad,ymax+ypad)
        lab.text(.02,.97,f'{steps} steps   ·   {panel[0]["resolution"]} px',transform=lab.transAxes,
                 va='top',fontsize=9,color='#52616b')
        has_bias = any(r['protocol'] == 'sana_exact_bias400' for r in panel)
        compact = panel[0]['protocol']=='pixart_joint400' or has_bias
        spacing = .095 if compact else min(.16,.78/max(len(panel),1))
        show_sessions=len({r.get('common_timing_session') for r in panel})>1
        occurrences=Counter()
        for j,r in enumerate(panel):
            color,mark=styles[r['style']]
            repetition=occurrences[(color,mark)]
            occurrences[(color,mark)]+=1
            if repetition:
                mark=('^','v','P','X')[(repetition-1)%4]
            ax.plot([r['min_seconds'],r['max_seconds']],[r['fid']]*2,color=color,alpha=.52,lw=1.25)
            ax.scatter(r['seconds'],r['fid'],color=color,marker=mark,s=78 if mark=='*' else 50,
                       edgecolors='white',linewidths=.6,zorder=3)
            if r.get('source_protocol') in SANA_FINALISTS:
                ax.vlines(r['seconds'],r['fid_t95_lo'],r['fid_t95_hi'],color=color,alpha=.75,lw=1.2)
            y=(.86 if compact else .81)-j*spacing
            lab.scatter(.04,y,s=36,marker=mark,color=color,transform=lab.transAxes)
            label=r['label']
            if show_sessions:
                label+=f" [{r['common_timing_session']}]"
            metrics=f'{r["fid"]:.3f} FID   ·   {r["seconds"]:.3f} s'
            if r['protocol'] in ('sana_joint400','sana_public400') and not has_bias:
                label+=f'  ({r["native_projection_count"]}/{r["total_projection_count"]} NVFP4)'
                metrics+=f'   ·   {r["speedup_vs_bf16"]:.2f}× BF16'
            lab.text(.11,y,label,va='center',transform=lab.transAxes,fontsize=7.6 if compact else 8.2)
            subline=.048 if compact else .057
            if show_sessions:
                subline=min(subline,.42*spacing)
            lab.text(.11,y-subline,metrics,
                     va='center',transform=lab.transAxes,fontsize=6.9 if compact else 7.3,color='#54636d')
        if model=='flux_dev' and panel[0]['protocol']=='flux_dev_pooled256':
            deployed={r['method']:r for r in panel if r['protocol']=='flux_dev_pooled256'}
            if {'pooled','unit'} <= deployed.keys():
                primary=[d for d in paired if d['model']==model and d['protocol']=='flux_dev_pooled256' and d['primary']]
                candidate,control=deployed['pooled'],deployed['unit']
                if (len(primary)!=1 or primary[0]['contrast']!='pooled_minus_unit' or
                        primary[0]['source_sha256']!=candidate['score_sha256'] or
                        control['score_sha256']!=candidate['score_sha256'] or
                        not isclose(primary[0]['difference'], candidate['fid']-control['fid'], abs_tol=1e-7,rel_tol=0)):
                    raise ValueError('Missing paired FLUX-dev contrast for displayed native endpoints')
                difference=primary[0]['difference']
                low,high=primary[0]['approximate_t95']
                paired_columns[(model,candidate['protocol'],'pooled')]=dict(
                    selected_minus_unit_fid=difference,paired_t95_lo=low,paired_t95_hi=high)
                lab.text(.02,.15,'Pooled pick − official NVFP4',transform=lab.transAxes,fontsize=7.5)
                lab.text(.02,.07,f'ΔFID {difference:+.2f}  [{low:+.2f}, {high:+.2f}] (95%)',
                         transform=lab.transAxes,fontsize=7.2,color='#475965')
        if model=='pixart' and panel[0]['protocol'] in ('pixart_masked_kv5000','unified_native5000'):
            pairs=[d for d in paired if (d['model'],d['protocol'])==(model,'pixart_masked_kv5000') and d['primary']]
            if len(pairs)!=1 or pairs[0]['contrast']!='fid_minus_svd32' or pairs[0]['baseline']!='svd32':
                raise ValueError('Missing primary PixArt K/V FID5000 contrast')
            d=pairs[0]
            # A common chart can display the same bank and clock through an inherited row.
            arms=[next((r for r in panel if r['feature_sha256']==d[key] and r['timing_sha256']==d['timing_sha256']),None)
                  for key in ('candidate_feature_sha256','control_feature_sha256')]
            candidate,control=arms
            if (candidate is None or control is None
                    or not isclose(candidate['fid']-control['fid'],d['difference'],abs_tol=1e-6,rel_tol=0)):
                raise ValueError('Primary PixArt K/V contrast differs from the displayed banks or clock')
            low,high=d['approximate_t95']
            paired_columns[(model,candidate['protocol'],candidate['method'])]=dict(
                kv_minus_svd32_fid=d['difference'],kv_minus_svd32_t95_lo=low,kv_minus_svd32_t95_hi=high)
            session=f" [{candidate['common_timing_session']}]" if show_sessions else ''
            ax.annotate(f"FID-selected K/V − SVD32{session}  {d['difference']:+.3f}  [{low:+.3f}, {high:+.3f}] (95%)",
                        xy=(0,0),xycoords='axes fraction',xytext=(0,-35),textcoords='offset points',
                        fontsize=7.4,color='#475965')
        if panel[0]['protocol'] in ('sana_cfg_factorial400','sana_official_int4_400'):
            protocol=panel[0]['protocol']
            cfg=protocol=='sana_cfg_factorial400'
            name='quantization_interaction' if cfg else 'public_nvfp4_minus_official_int4'
            deltas=[d for d in paired if (d['model'],d['protocol'])==(model,protocol) and d['primary']]
            if len(deltas)!=1 or deltas[0]['contrast']!=name or deltas[0]['source_sha256']!=panel[0]['score_sha256']:
                raise ValueError('Missing matched primary SANA comparison')
            item=deltas[0]
            low,high=item['approximate_t95']
            label='CFG change on NVFP4 minus BF16' if cfg else 'Public NVFP4 minus official INT4'
            lab.text(.02,.18,label,fontsize=7.3,va='center',transform=lab.transAxes)
            lab.text(.02,.095,f"ΔFID {item['difference']:+.2f}  [{low:+.2f}, {high:+.2f}]",fontsize=7.2,
                     va='center',transform=lab.transAxes)
        if panel[0]['protocol'] == 'sana_public400':
            primary = [d for d in paired if (d['model'],d['protocol'])==('sana','sana_public400') and d['primary']]
            if (len(primary)!=1 or (primary[0]['candidate'],primary[0]['baseline'])!=('image_fid','public_nvfp4')
                    or primary[0]['source_sha256']!=panel[0]['score_sha256']):
                raise ValueError('Missing paired FID-selected K versus released SVDQ contrast')
            delta = primary[0]
            lo,hi=delta['approximate_t95']
            if has_bias:
                observed = [d for d in paired if d['model'] == model and d['protocol'] == 'sana_exact_bias400'
                            and d['candidate'] == 'half' and d['baseline'] == 'zero']
                rebuilt = next(r for r in panel if r['protocol'] == 'sana_exact_bias400')
                if len(observed) != 1 or observed[0]['source_sha256'] != rebuilt['score_sha256']:
                    raise ValueError('Missing within-backend paired SANA bias result')
                shown = observed[0]
                lo, hi = shown['approximate_t95']
                caption = f"Half bias − rebuilt zero  {shown['difference']:+.2f}"
                paired_columns[(model,'sana_exact_bias400','half')] = dict(selected_minus_zero_fid=shown['difference'],
                                                                         paired_t95_lo=lo,paired_t95_hi=hi)
            else:
                caption = f"FID-selected K − released  {delta['difference']:+.2f}"
            lab.text(.025,.061,caption,fontsize=7.2,
                     va='center',transform=lab.transAxes)
            lab.text(.025,.002,f"Paired 95% interval  [{lo:+.2f}, {hi:+.2f}]",fontsize=6.9,color='#475965',
                     va='center',transform=lab.transAxes)
            paired_columns[(model,'sana_public400','image_fid')]=dict(selected_minus_release_fid=delta['difference'],
                    paired_t95_lo=delta['approximate_t95'][0],paired_t95_hi=delta['approximate_t95'][1])
        fused = {r['method'].split('/')[-1]:r for r in panel if r.get('source_protocol') in ('sana_public5000','sana_exact_bias5000')}
        if fused:
            contrasts = [d for d in paired if d['protocol'] in ('sana_public5000','sana_exact_bias5000') and d['model']==model]
            for d in contrasts:
                r = fused[d['candidate']]
                if r['score_sha256'] != d['source_sha256']:
                    raise ValueError('Paired fused SANA interval uses another study')
                bounds = d['approximate_t95']
                key = (model,r['protocol'],r['method'])
                prefix = 'minus_'+d['baseline']
                paired_columns.setdefault(key,{}).update({prefix+'_fid':d['difference'],prefix+'_t95_lo':bounds[0],prefix+'_t95_hi':bounds[1]})
            if len(fused)>1:
                primary = [d for d in contrasts if d['primary']]
                if len(primary)!=1:
                    raise ValueError('Missing primary fused SANA interval')
                d = primary[0]
                label = 'Half − rebuilt zero' if d['protocol']=='sana_exact_bias5000' else 'Overlay − release'
                lo,hi = d['approximate_t95']
                ax.annotate(f"{label}  {d['difference']:+.3f}  [{lo:+.3f}, {hi:+.3f}] (95%)",
                            xy=(0,0), xycoords='axes fraction', xytext=(0,-35), textcoords='offset points',
                            fontsize=7.4, color='#475965')
        annotations_drawn = int(len(fused)>1)
        for study, label in SANA_FINALISTS.items():
            trial = [r for r in panel if r.get('source_protocol')==study]
            if not trial:
                continue
            pairs=[d for d in paired if (d['model'],d['protocol'])==(model,study)]
            if len(pairs)!=1 or not pairs[0]['primary'] or pairs[0]['baseline']!='stock' or len(trial)!=2:
                raise ValueError('Missing paired final SANA result')
            delta=pairs[0]
            arms={r['method'].split('/')[-1]:r for r in trial}
            if (set(arms)!={delta['candidate'],'stock'} or any(r['score_sha256']!=delta['source_sha256'] for r in trial)
                    or not isclose(arms[delta['candidate']]['fid']-arms['stock']['fid'],delta['difference'],abs_tol=1e-5,rel_tol=0)):
                raise ValueError('Final SANA interval uses another source')
            low,high=delta['approximate_t95']
            candidate=arms[delta['candidate']]
            prefix=label+'_minus_stock'
            paired_columns[(model,candidate['protocol'],candidate['method'])]={
                prefix+'_fid':delta['difference'], prefix+'_t95_lo':low, prefix+'_t95_hi':high}
            ax.annotate(f"{label.title()} − stock  {delta['difference']:+.3f}  [{low:+.3f}, {high:+.3f}] (95%)",
                        xy=(0,0),xycoords='axes fraction',xytext=(0,-35-13*annotations_drawn),
                        textcoords='offset points',fontsize=7.4,color='#475965')
            annotations_drawn+=1
        if panel[0]['protocol'] == 'flux_terminal5000':
            contrasts = [d for d in paired if (d['model'],d['protocol']) == (model,'flux_terminal5000')]
            controls = {'static':'all-step', 'unit':'custom unit', 'official':'official'}
            if ({d['baseline'] for d in contrasts} != set(controls) or len(contrasts) != 3
                    or any(d['candidate']!='terminal' or d['source_sha256']!=panel[0]['score_sha256'] for d in contrasts)):
                raise ValueError('Missing or mismatched paired final FLUX contrasts')
            lab.text(.025,.207,'Last-call ΔFID · paired 95% intervals',fontsize=6.9,color='#475965',
                     va='center',transform=lab.transAxes)
            for k,d in enumerate(contrasts):
                lo,hi = d['approximate_t95']
                paired_columns[(model,d['protocol'],d['baseline'])] = dict(terminal_minus_method_fid=d['difference'],
                                                                           paired_t95_lo=lo,paired_t95_hi=hi)
                lab.text(.025,.151-.054*k,
                         f"Δ vs {controls[d['baseline']]}  {d['difference']:+.2f}  [{lo:+.2f}, {hi:+.2f}]",
                         fontsize=6.8,color='#475965',va='center',transform=lab.transAxes)
        context='flux_schnell_context5000'
        if model=='flux' and any(r.get('source_protocol')==context for r in panel):
            d, = [d for d in paired if d['model']==model and d['protocol']==context and d['primary']]
            candidate, = [r for r in panel if r.get('source_protocol')==context and r['method'].split('/')[-1]=='adaptive']
            if (candidate['score_sha256']!=d['source_sha256'] or d['baseline']!='challenger' or d['candidate']!='adaptive'):
                raise ValueError('Different paired T5 final measurements')
            low,high=d['approximate_t95']
            ax.annotate(f"T5 − fixed FF  {d['difference']:+.3f}  [{low:+.3f}, {high:+.3f}] (95%)",
                        xy=(0,0),xycoords='axes fraction',xytext=(0,-35),textcoords='offset points',
                        fontsize=7.4,color='#475965')
            paired_columns[(model,candidate['protocol'],candidate['method'])]=dict(
                t5_minus_fixed_ff_fid=d['difference'],t5_minus_fixed_ff_t95_lo=low,t5_minus_fixed_ff_t95_hi=high)
        if panel[0]['protocol']=='unified_native5000' and model in ('flux','flux_dev'):
            for d in paired:
                if d['model']!=model:
                    continue
                source=d['protocol']
                if source==context:
                    continue
                arm=d['baseline'] if model=='flux' else d['candidate']
                observed=[r for r in panel if r.get('source_protocol')==source and r['method']==source+'/'+arm]
                if not observed:
                    continue
                r,=observed
                if r['score_sha256']!=d['source_sha256']:
                    raise ValueError('Common paired interval uses another measurement')
                lo,hi=d['approximate_t95']
                key='terminal_minus_method_fid' if model=='flux' else 'selected_minus_unit_fid'
                paired_columns[(model,r['protocol'],r['method'])]={key:d['difference'],'paired_t95_lo':lo,'paired_t95_hi':hi}
        for ref in timing_only:
            if ref['model']==model and ref['protocol']==panel[0]['protocol']:
                lab.text(.11,.045 if compact else .12,f"{ref['label']} timing only · {ref['seconds']:.3f} s",transform=lab.transAxes,
                         va='center',fontsize=7.5,color='#475965')
    fig.text(.075,.958,'Native NVFP4 diffusion on RTX 5090',fontsize=20,fontweight='bold',color='#1b3344')
    fig.text(.075,.921,'Ordinary deployment  ·  matched MJHQ reference images  ·  batch size 1',
             fontsize=10.5,color='#475965')
    fig.text(.075,.028,'Latency includes cached embeddings, denoising and VAE decoding. Horizontal lines span ten timed calls. '
             'Compare FID within each panel.',fontsize=8.2,color='#475965')
    notes=[]
    if any(len({r['common_timing_session'] for r in selected if r['model']==model and r.get('common_timing_session')})>1
           for model in STUDIES):
        notes.append('T1, T2, … identify separate timing sessions within each model.')
    if any(r.get('source_protocol') in SANA_FINALISTS for r in selected):
        studies = ' and '.join(name for protocol,name in SANA_FINALISTS.items()
                               if any(r.get('source_protocol')==protocol for r in selected))
        notes.append(f'Vertical bars on the SANA {studies} comparison show 95% prompt-deletion intervals.')
    if common_updates is not None:
        waiting=[v['label'] for v in common_updates.values() if v['status']=='pending']
        if waiting:
            notes.append('FID5000 is pending for '+', '.join(waiting)+'.')
    if notes:
        fig.text(.075,.010,' '.join(notes),fontsize=8,color='#475965')
    for suffix in ('png','pdf'):
        path=output/f'fid_latency_main.{suffix}'
        tmp=path.with_suffix('.tmp')
        metadata = {'CreationDate': None} if suffix == 'pdf' else None
        fig.savefig(tmp,format=suffix,dpi=170,metadata=metadata)
        tmp.replace(path)
    plt.close(fig)
    buf=StringIO()
    columns=['model','protocol','method','label','count','steps','resolution','fid','seconds','min_seconds',
             'max_seconds','calls','quality_manifest_sha256','score_source','timing_source']
    if any(r.get('common_timing_session') for r in selected):
        columns.extend(['source_protocol','common_timing_session','feature_path','feature_sha256','timing_sha256',
                        'score_sha256','selection_source','selection_sha256'])
    if any(r['protocol'] in ('pixart_joint400','sana_joint400','sana_public400','sana_depth400','sana_depth5000','sana_cfg_factorial400','sana_official_int4_400') for r in selected):
        columns.extend(k for k in ('speedup_vs_bf16','native_projection_count','total_projection_count','parameters_json',
                                   'feature_path','feature_sha256','timing_sha256') if k not in columns)
    if any(r.get('source_protocol') in ('sana_public5000','sana_exact_bias5000') for r in selected):
        columns.extend(k for k in ('parameters_json','native_projection_count','total_projection_count') if k not in columns)
    if any(r['protocol'] in ('flux_terminal400','flux_terminal5000') for r in selected):
        columns.extend(k for k in ('parameters_json','feature_path','feature_sha256','timing_sha256','selection_source',
                                   'selection_sha256','score_sha256') if k not in columns)
    if any(r.get('trial_kind') for r in selected):
        columns.extend(k for k in ('trial_kind','parameters_json','state_sha256','checkpoint_sha256','reference_array_sha256',
                                   'feature_path','feature_sha256','timing_sha256','selection_source','selection_sha256','score_sha256')
                       if k not in columns)
    if any(r.get('source_protocol') in SANA_FINALISTS for r in selected):
        columns.extend(['fid_t95_lo','fid_t95_hi'])
    if paired_columns:
        columns.extend(dict.fromkeys(k for values in paired_columns.values() for k in values))
    writer=csv.DictWriter(buf,fieldnames=columns,extrasaction='ignore')
    writer.writeheader()
    writer.writerows(dict(r,**paired_columns.get((r['model'],r['protocol'],r['method']),{})) for r in selected)
    atomic_write_text(output/'fid_latency_main.csv',buf.getvalue())
