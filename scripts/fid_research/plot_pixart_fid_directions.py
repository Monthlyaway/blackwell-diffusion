"""Compare measured PixArt FID40 changes and proposed static gain directions."""
import csv
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from atomic_metadata import atomic_write_text
from search_fid_features import ROOT, digest

PIX = ROOT/'results/pixart'
OUT = ROOT/'results/reports/direct_fid'
STE = PIX/'trajectory_gain_fid_v1/fit/completion.json'
FD = PIX/'trajectory_gain_finite_difference_v1/fit/completion.json'
COMPARE = FD.parent/'ste_comparison.json'
LOCAL = PIX/'trajectory_local_kv_secant_v1/fit.json'


def read(path):
    return json.loads(path.read_text())


def evidence():
    ste, fd, comparison = read(STE), read(FD), read(COMPARE)
    if (ste['n']!=40 or fd['physical_probe_images']!=160 or fd['center_features']!=ste['features']
            or abs(ste['fid']-fd['center_fid'])>1e-7
            or comparison['parent_fit']!=digest(STE) or comparison['secant_fit']!=digest(FD)):
        raise ValueError('Expected matched PixArt native FID40 gradient measurements')
    m=fd['endpoint_fids']
    measured={k:[m[k+'_minus']-ste['fid'],0.,m[k+'_plus']-ste['fid']] for k in ('k','v')}
    vectors={'Observed FID difference':fd['fid_secant']['components'],
            'Measured feature change':fd['projected_feature_secant']['components'],
            'Full 20-step STE':ste['full_gradient'],'Final-step STE':ste['terminal_gradient']}
    if not np.allclose(vectors['Observed FID difference'],[(v[2]-v[0])/.25 for v in measured.values()]):
        raise ValueError('Changed physical gain radius')
    if LOCAL.exists():
        local=read(LOCAL)
        if local['physical']!=vectors['Observed FID difference'] or local['original_ste']!=ste['full_gradient']:
            raise ValueError('Changed local gain comparison')
        vectors['Native K/V output secant']=local['gradient']
    return ste['fid'], measured, {k:np.asarray(v,dtype=float) for k,v in vectors.items()}


def main():
    fid, measured, vectors=evidence()
    fig, (ax, ax2) = plt.subplots(1,2,figsize=(10.8,5.15),gridspec_kw={'width_ratios':[1.05,1]})
    fig.subplots_adjust(left=.081,right=.97,bottom=.27,top=.80,wspace=.4)
    fig.suptitle('Which gain update does image FID support?',fontsize=17,weight='bold',x=.08,ha='left',y=.965)
    fig.text(.081,.876,'PixArt-Σ   ·   40 generated images and 2,500 real references   ·   fixed-order native NVFP4',fontsize=10,color='#445462')
    offsets=np.array([-.125,0,.125])
    baseline_color='#384551'
    colors=['#165d7d','#ca6631']
    ax.axhline(0,color='#a0a9ac',lw=.9)
    for key,col in zip(('k','v'),colors,strict=True):
        y=measured[key]
        ax.plot(offsets,y,color=col,marker='o',lw=1.6,ms=6,label=f'Vary {key.upper()} gain')
        for idx in (0,2):
            ax.annotate(f'{y[idx]:+.2f}',(offsets[idx],y[idx]),xytext=(0,7 if y[idx]>0 else -13),
                        textcoords='offset points',ha='center',color=col,fontsize=9)
    ax.plot(0,0,'o',color=baseline_color,ms=5)
    ax.set(title='Measured changes from the center',xlabel='Gain change from 0.5',ylabel='ΔFID40   (lower is better)',
           xlim=(-.155,.155),ylim=(-6.4,8),xticks=offsets,xticklabels=['−0.125','0','+0.125'])
    ax.legend(loc='upper left',frameon=False,fontsize=9)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',lw=.6,alpha=.2)
    colors=['#142f47','#46a6ad','#b53950','#db8b22','#7e57a3']
    symbols=['o','s','D','^','P']
    ax2.add_artist(plt.Circle((0,0),1,fill=False,color='#b5c0c8',lw=.9))
    ax2.axhline(0,color='#c1c7cb',lw=.7)
    ax2.axvline(0,color='#c1c7cb',lw=.7)
    for (name,g),col,marker in zip(vectors.items(),colors,symbols):
        norm=np.linalg.norm(g)
        v=-g/norm if norm else g
        ax2.annotate('',xy=v,xytext=(0,0),arrowprops=dict(arrowstyle='->',color=col,alpha=.88,lw=1.5,shrinkA=0,shrinkB=0))
        ax2.plot(*v,color=col,marker=marker,ms=6,label=name)
    ax2.set(xlim=(-1.15,1.15),ylim=(-1.15,1.15),xticks=[-1,0,1],yticks=[-1,0,1],
            aspect='equal',title='Unit descent directions',xlabel='K gain',ylabel='V gain')
    ax2.spines[['top','right','left','bottom']].set_visible(False)
    ax2.legend(loc='upper center',bbox_to_anchor=(.45,-.24),ncol=2,frameon=False,fontsize=8,columnspacing=.9)
    fig.text(.081,.13,f'Center FID40 = {fid:.2f}. Each endpoint changes one physical gain.',fontsize=8,color='#445462')
    fig.text(.081,.093,'The right panel normalizes each direction to length one.',fontsize=8,color='#445462')
    OUT.mkdir(parents=True,exist_ok=True)
    for ext in ('png','pdf'):
        path=OUT/('pixart_fid40_directions.'+ext)
        tmp=path.with_suffix('.tmp')
        fig.savefig(tmp,format=ext,dpi=180,bbox_inches='tight',pad_inches=.19)
        tmp.replace(path)
    plt.close(fig)
    buf=io.StringIO()
    w=csv.writer(buf)
    w.writerow(['method','dFID_dK','dFID_dV','cosine_to_observed_secant'])
    physical=vectors['Observed FID difference']
    for name,v in vectors.items():
        den=np.linalg.norm(v)*np.linalg.norm(physical)
        w.writerow([name,*v,float(np.dot(v,physical)/den) if den else ''])
    atomic_write_text(OUT/'pixart_fid40_directions.csv',buf.getvalue())
    if LOCAL.exists():
        sources = dict(local_fit=digest(LOCAL), ste_fit=digest(STE), endpoint_fit=digest(FD),
                       png=digest(OUT/'pixart_fid40_directions.png'), csv=digest(OUT/'pixart_fid40_directions.csv'))
        atomic_write_text(OUT/'pixart_fid40_local_directions.json',json.dumps(sources,indent=2)+'\n')


if __name__=='__main__':
    main()
