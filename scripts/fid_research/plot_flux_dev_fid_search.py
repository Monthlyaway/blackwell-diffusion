"""Plot both actual FID objectives for the same nine native FLUX.1-dev gain settings."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from flux_dev_pooled_screen import OUT, screen


def main():
    receipt,_,_=screen()
    scores=receipt['points']
    base=next(s for s in scores if s['gains']==[1.,1.])
    styles=(('fid128_matched','128 matching references','#33668b','o'),
            ('fid128_real2500','2,500 independent references','#9f4a1d','s'))
    out=OUT.parents[1]/'reports/direct_fid'
    out.mkdir(parents=True,exist_ok=True)
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False}):
        fig,axes=plt.subplots(1,2,figsize=(8.5,3.65),sharey=True)
        fig.subplots_adjust(left=.09,right=.985,top=.77,bottom=.22,wspace=.13)
        for j,ax in enumerate(axes):
            sweep=sorted((s for s in scores if s['gains'][1-j]==1.),key=lambda s:s['gains'][j])
            gains=[s['gains'][j] for s in sweep]
            if len(gains)!=5:
                raise ValueError('The two measured axial sweeps must have the same unit center')
            ax.grid(axis='y',color='#dce0e3',lw=.7)
            ax.axhline(0,color='#565c62',lw=.9)
            for field,label,color,marker in styles:
                delta=[s[field]-base[field] for s in sweep]
                ax.plot(gains,delta,marker=marker,markersize=5,color=color,label=label,linewidth=1.55)
            ax.set_xticks(gains,['.9375','.96875','1','1.03125','1.0625'])
            ax.set_ylim(-1.1,10.2)
            ax.set_xlabel(['Attention gain','Feed-forward gain'][j])
        axes[0].set_ylabel('FID difference from unit gains')
        best=min(scores,key=lambda s:s['fid128_real2500'])
        gain=best['gains']
        axis=next(j for j in (0,1) if gain[j]!=1.)
        d=best['fid128_real2500']-base['fid128_real2500']
        axes[axis].annotate(f'{d:+.3f}',(gain[axis],d),xytext=(-6,5),textcoords='offset points',
                            ha='right',va='bottom',color=styles[1][2],fontsize=8)
        fig.text(.09,.94,'FLUX.1-dev gain search',fontsize=15,weight='bold',color='#253844')
        fig.text(.09,.865,'Same 128 generated prompts per configuration  ·  50 denoising steps  ·  Native NVFP4',color='#424d55')
        handles,names=axes[0].get_legend_handles_labels()
        fig.legend(handles,names,loc='lower center',bbox_to_anchor=(.52,.005),ncol=2,frameon=False)
        for ext in ('png','pdf'):
            fig.savefig(out/('flux_dev_fid_queries.'+ext),dpi=180)
        plt.close(fig)


if __name__=='__main__':
    main()
