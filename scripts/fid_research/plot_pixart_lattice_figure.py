"""Draw the held-out PixArt rank-32 factorial experiment from verified deployment rows."""
from collections import Counter
import csv
from io import StringIO
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter

from atomic_metadata import atomic_write_text
from pixart_lattice_fid_statistics import BACKENDS, contrast_definitions

PANEL = 'pixart_lattice400'
WEIGHTS = {'svd32': ('Original SVD32', 'o'), 'keys': ('K update', '^'), 'values': ('V update', 's'),
           'keys_values': ('Full K/V update', 'D'), 'half_keys_values': ('Half K/V update', 'v')}
ROLES = {'baseline': 'Original', 'release_selected': 'Release pick', 'hybrid_selected': 'Hybrid pick'}
COLORS = {'release': '#345b87', 'hybrid': '#007669'}
INK = '#20303a'
MUTED = '#52636d'


def contrast_labels():
    labels = {'primary_deployed': 'Hybrid pick on hybrid − original on release'}
    for backend in BACKENDS:
        labels[backend+'_hybrid_selection_minus_release_selection'] = 'Hybrid pick − release pick  ·  '+backend
        for role in ('release_selected','hybrid_selected'):
            labels[backend+'_'+role+'_minus_baseline'] = ROLES[role]+' − original  ·  '+backend
    for role in ROLES:
        labels['hybrid_minus_release_'+role] = 'Hybrid − release  ·  '+ROLES[role].lower()
    labels['selection_by_backend_interaction'] = 'Selection × backend interaction'
    return labels


def csv_text(rows):
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({k:json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(',',':')) if isinstance(v,(dict,list,tuple))
                         else v for k,v in row.items()})
    return buf.getvalue()


def assemble(report):
    roles, search = report['roles'],report['search_fids']
    winners = {b:report[b+'_winner'] for b in BACKENDS}
    point_map = {row['method']:row for row in report['rows']}
    expected = {method for mappings in roles.values() for method in mappings.values()}
    if set(roles)!=set(BACKENDS) or set(search)!=set(BACKENDS):
        raise ValueError('Missing release or hybrid study')
    if set(point_map)!=expected or len(point_map)!=len(report['rows']):
        raise ValueError('Incomplete physical deployments or duplicate method')
    role_weights = dict(baseline='svd32',release_selected=winners['release'],hybrid_selected=winners['hybrid'])
    points = []
    for backend in BACKENDS:
        if set(roles[backend])!=set(ROLES):
            raise ValueError('Incomplete crossing of physical weights and backends')
        for method in dict.fromkeys(roles[backend][role] for role in ROLES):
            point = point_map[method]
            aliases = [role for role in ROLES if roles[backend][role]==method]
            if ((point['model'],point['protocol'],point['count'])!=('pixart',PANEL,400) or point['backend']!=backend or set(aliases)!=set(point['roles']) or set(role_weights[r] for r in aliases)!={point['candidate']}
                    or point['candidate'] not in WEIGHTS or point['calls']!=10
                    or not all(math.isfinite(point[k]) for k in ('fid','fid_t95_lo','fid_t95_hi','seconds','min_seconds','max_seconds'))
                    or not (0<point['min_seconds']<=point['seconds']<=point['max_seconds'])
                    or not (point['fid_t95_lo']<=point['fid']<=point['fid_t95_hi'])):
                raise ValueError('Inconsistent physical alias, FID interval or clock')
            points.append(dict(point,roles=aliases,release_search_fid200=search['release'][point['candidate']],
                               hybrid_search_fid200=search['hybrid'][point['candidate']]))
    if len({(p['backend'],p['candidate']) for p in points})!=len(points):
        raise ValueError('Repeated physical deployment of a weight')
    shared = {}
    for key in ('score_source','score_sha256','timing_source','timing_sha256','quality_manifest_sha256','reference_path',
                'reference_sha256','selection_source','selection_sha256'):
        values = {p[key] for p in points}
        if len(values)!=1:
            raise ValueError('Different source for factorial contrast: '+key)
        shared[key] = values.pop()
    definitions = contrast_definitions(roles)
    if set(definitions)!=set(report['contrasts']):
        raise ValueError('Missing or extra registered contrast')
    contrasts = []
    labels = contrast_labels()
    for name, terms in definitions.items():
        summary = report['contrasts'][name]
        combined = Counter()
        for method,sign in terms:
            combined[method] += sign
        coeff = {method:k for method,k in combined.items() if k}
        estimate, (lo,hi) = summary['estimate'],summary['approximate_t95']
        observed = sum(point_map[method]['fid']*k for method,k in coeff.items())
        if (summary['coefficients']!=coeff or not math.isclose(observed,estimate,rel_tol=0,abs_tol=1e-6) or
                not all(map(math.isfinite,(lo,hi))) or not lo<=estimate<=hi or (not coeff and (estimate,lo,hi)!=(0.,0.,0.))):
            raise ValueError('Contrast disagrees with measured physical deployments: '+name)
        aliases = {method:point_map[method]['roles'] for method,_ in terms}
        contrasts.append(dict(contrast=name,label=labels[name],**summary,t95_lo=lo,t95_hi=hi,
                              terms=terms,role_aliases=aliases,**shared))
    return points, contrasts


def figure(points, contrasts):
    fig = plt.figure(figsize=(13.4,6.25))
    fig.text(.055,.943,'PixArt-Σ rank-32 reduction and FID-selected K/V weights',size=17,weight='bold',color=INK)
    fig.text(.055,.897,'Held-out MJHQ400  ·  RTX 5090  ·  1024 × 1024  ·  20 steps  ·  batch 1',size=10,color=MUTED)
    ax = fig.add_axes([.072,.435,.275,.345])
    ax.set_title('Ordinary deployment',loc='left',size=12,pad=10)
    for p in points:
        color = COLORS[p['backend']]
        # Different marker sizes leave both backends visible at coincident coordinates.
        released = p['backend']=='release'
        ax.hlines(p['fid'],p['min_seconds'],p['max_seconds'],colors=color,alpha=.5,lw=1.2)
        ax.scatter(p['seconds'],p['fid'],marker=WEIGHTS[p['candidate']][1],s=82 if released else 30,
                   facecolors='none' if released else color,edgecolors=color,linewidths=1.3,zorder=4 if released else 3)
    ax.margins(x=.12,y=.2)
    ax.set_xlabel('Median seconds per image')
    ax.set_ylabel('FID400')
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    ax.grid(alpha=.18)
    handles=[Line2D([],[],color=COLORS[b],marker='o',markerfacecolor='none' if b=='release' else COLORS[b],
                    linestyle='none',label=b.capitalize()+' reduction') for b in BACKENDS]
    ax.legend(handles=handles,loc='upper left',bbox_to_anchor=(-.04,-.29),ncols=2,frameon=False,fontsize=8.5,
              handletextpad=.25,columnspacing=.6,borderaxespad=0)
    fig.text(.066,.275,'K/V weights',size=9.5,weight='bold',color=INK)
    fig.text(.215,.275,'Deployment roles',size=9.5,weight='bold',color=INK)
    for i,p in enumerate(x for x in points if x['backend']=='release'):
        y=.23-.045*i
        label, marker = WEIGHTS[p['candidate']]
        fig.add_artist(Line2D([.074],[y+.004],marker=marker,color=INK,markerfacecolor='none',linestyle='none',
                              transform=fig.transFigure,markersize=6))
        fig.text(.088,y,label,size=8.6,color=INK)
        fig.text(.215,y,' / '.join(ROLES[role] for role in p['roles']),size=8.1,color=MUTED)
    fig.text(.402,.81,'Paired FID400 differences',size=12,weight='bold',color=INK)
    ci = fig.add_axes([.681,.155,.165,.59])
    ci.axvline(0,color='#85929b',linewidth=.8,zorder=0)
    ci.set_ylim(len(contrasts)-.5,-.5)
    ci.set_yticks([])
    ci.set_xlabel('ΔFID')
    ci.xaxis.set_major_locator(MaxNLocator(4))
    ci.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    ci.spines[['top','left','right']].set_visible(False)
    fig.text(.402,.757,'Comparison',color=MUTED,size=9)
    fig.text(.858,.757,'ΔFID  [95% interval]',color=MUTED,size=9)
    for i,c in enumerate(contrasts):
        primary = c['contrast']=='primary_deployed'
        color = COLORS['hybrid'] if primary else '#526775'
        lo,hi = c['t95_lo'],c['t95_hi']
        estimate = c['estimate']
        ypos = .155+.59*(1-(i+.5)/len(contrasts))
        fig.text(.402,ypos,c['label'],size=8.3,va='center',weight='bold' if primary else 'normal',color=INK)
        ci.hlines(i,lo,hi,color=color,lw=1.45)
        ci.scatter(estimate,i,marker='D' if primary else 'o',s=24 if primary else 16,
                   facecolors=color if c['coefficients'] else 'white',edgecolors=color,linewidths=1.1)
        number = f'{estimate:+.3f}  [{lo:+.3f}, {hi:+.3f}]' if c['coefficients'] else '0  (shared weights)'
        fig.text(.858,ypos,number,size=8,va='center',color=color,weight='bold' if primary else 'normal')
    ci.margins(x=.12)
    fig.text(.055,.048,'Picks minimize each backend’s FID200 search. Timing ranges span ten calls. '
             'Intervals use ten paired, category-balanced prompt deletions and a t(9) critical value.',fontsize=8.7,color=MUTED)
    return fig


def render(report,output):
    points,contrasts=assemble(report)
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    with plt.rc_context({'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.edgecolor':'#a5afb5','axes.labelcolor':INK,'font.size':9}):
        fig=figure(points,contrasts)
        try:
            for ext in ('png','pdf'):
                with NamedTemporaryFile(dir=output,suffix='.'+ext,delete=False) as stream:
                    temp=Path(stream.name)
                try:
                    fig.savefig(temp,dpi=170,metadata={'CreationDate':None} if ext=='pdf' else None)
                    temp.replace(output/('pixart_lattice_fid400.'+ext))
                finally:
                    temp.unlink(missing_ok=True)
        finally:
            plt.close(fig)
    atomic_write_text(output/'pixart_lattice_fid400.csv',csv_text(points))
    atomic_write_text(output/'pixart_lattice_contrasts400.csv',csv_text(contrasts))
