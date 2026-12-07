"""Plot native suffix-replay FID changes and the bias-gradient predictions for the measured PixArt updates."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=Path('results/pixart/last_step_replay_v2'))
    args=parser.parse_args()
    training=json.loads((args.run/'training.json').read_text())
    rank=json.loads((args.run/'selection.json').read_text())
    if len(training['iterations'])!=2 or rank['train_count']!=40 or rank['rerank_count']!=40:
        raise ValueError('The figure requires both registered rounds and both 40-row panels')
    fig,axes=plt.subplots(1,3,figsize=(12.2,3.6),gridspec_kw={'width_ratios':[1,1,.94]})
    for ax in axes:
        ax.grid(axis='y',alpha=.24)
        ax.spines[['top','right']].set_visible(False)
        ax.axhline(0,linewidth=.8,color='#7a8794')
        ax.tick_params(labelsize=8)
    for ax,it in zip(axes[:2],training['iterations'],strict=True):
        values={float(k):v for k,v in it['perturbations'].items()}
        values[0]={'observed_delta':0.,'bias_gradient_prediction':0.}
        x=np.array(sorted(values))
        for key,style,c,name in [('observed_delta','o-','#005f73','Measured'),
                                 ('bias_gradient_prediction','s--','#a74421','First-order prediction')]:
            ax.plot(x,[values[k][key] for k in x],style,color=c,label=name,lw=1.4,ms=4)
        chosen=it['step']
        ax.scatter([chosen],[values[chosen]['observed_delta']],s=80,facecolors='none',edgecolors='#005f73',linewidths=1.2)
        ax.set(xlabel='Signed update / original bias RMS',title=f"Fit round {it['iteration']+1}")
        ax.set_ylim(-.016,.005)
    axes[0].set_ylabel('Change in mixed-bank FID1000')
    axes[0].legend(frameon=False,fontsize=8)
    ax=axes[2]
    stages=rank['ranked'];index=[r['iterate'] for r in stages]
    delta=np.array([r['fid1000']-stages[0]['fid1000'] for r in stages])
    ax.bar(index,delta,color=['#8c969f' if k==0 else '#00796b' for k in index],width=.52,zorder=3)
    ax.set_title('Fresh 40-row rerank')
    ax.set_xlabel('Frozen fit round')
    ax.set_xticks(index)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.set_ylim(min(delta)*1.34,max(.0007,max(delta)*1.34))
    for k,value in zip(index,delta,strict=True):
        ax.annotate(f'{value:+.4f}',(k,value),ha='center',va='top' if value<0 else 'bottom',
                    xytext=(0,-3 if value<0 else 3),textcoords='offset points',fontsize=8)
    fig.suptitle('PixArt-Σ · last-step native bias optimization',x=.08,ha='left',fontsize=14,weight='bold')
    fig.subplots_adjust(top=.78,bottom=.19,left=.077,right=.985,wspace=.36)
    for ext in ('png','pdf'):
        fig.savefig(args.run/f'fid_step_response.{ext}',dpi=190,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    main()
