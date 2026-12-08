"""Plot matched ordinary FID/latency and paired FID changes for the two SANA channel selection rules."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from sana_mjhq_crossfit_confirm import OUT as CROSS
from sana_mjhq_channel_holdout import OUT as PARENT, ROOT, digest, read, require

NATIVE='#176e88'
BF16='#b25d28'
DARK='#1e3340'


def load():
    studies = {}
    for key,folder,tag in [('parent',PARENT,'holdout'),('crossfit',CROSS,'confirm')]:
        end=folder/(tag+'_completion.json')
        scores=folder/(tag+'_result.json')
        require((folder/(tag+'.verified.sha256')).read_text().split()==[digest(end),str(end.relative_to(ROOT))],
                'Different verified study')
        result=read(scores)
        require(read(end)['result_sha256' if key=='parent' else 'result']==digest(scores)
                and result['n']==400 and result['timed_calls']==(40 if key=='parent' else 30),'Different measured endpoints')
        studies[key]=result
    a,b=studies['parent'],studies['crossfit']
    require(all(abs(a['fids'][k]-b['fids'][k])<1e-7 for k in ('native_stock','native_selected')) and b['parent_result_sha256']==digest(PARENT/'holdout_result.json'),
            'Different reused controls')
    return a,b


def plot():
    a,b=load()
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':9,'axes.edgecolor':'#acbdc4','axes.labelcolor':DARK,
                         'xtick.color':DARK,'ytick.color':DARK,'axes.titleweight':'bold','figure.facecolor':'white',
                         'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42}):
        fig,(left,right)=plt.subplots(1,2,figsize=(10.8,4.7),gridspec_kw={'width_ratios':[1.22,1]})
        fig.subplots_adjust(left=.072,right=.98,top=.78,bottom=.28,wspace=.43)
        fig.text(.072,.92,'SANA-1.6B terminal-channel updates',fontsize=16,fontweight='bold',color=DARK)
        fig.text(.072,.855,'400 held-out MJHQ prompts  ·  1024 × 1024  ·  20 steps  ·  RTX 5090  ·  batch 1',fontsize=10,color=DARK)
        left.set_title('Ordinary image FID and latency',loc='left',fontsize=11,pad=10)
        label_for={'stock':'Stock','selected':'Full fit','crossfit':'Cross-fit'}
        marker_for={'stock':'o','selected':'s','crossfit':'D'}
        for result,filled in [(a,False),(b,True)]:
            for arm,y in result['fids'].items():
                precision,role=arm.split('_')
                color=NATIVE if precision=='native' else BF16
                left.scatter(result['median_seconds'][arm],y,marker=marker_for[role],s=40,
                             facecolor=color if filled else 'white',edgecolor=color,linewidth=1.3,zorder=3)
        left.set_xlabel('Median seconds per image')
        left.set_ylabel('FID400')
        left.set_xlim(.47,1.22)
        left.set_ylim(104.47,106.03)
        left.grid(color='#e4ebed',linewidth=.7)
        handles=[Line2D([],[],marker=m,linestyle='none',color=DARK,markersize=5,label=label_for[k]) for k,m in marker_for.items()]
        left.legend(handles=handles,loc='upper right',frameon=False,handletextpad=.1,fontsize=8.5)
        right.set_title('Change from the stock configuration',loc='left',fontsize=11,pad=10)
        contrasts=[('NVFP4  ·  full fit',a['contrasts']['native_selected_minus_stock'],NATIVE),
                   ('NVFP4  ·  cross-fit',b['contrasts']['crossfit_minus_stock'],NATIVE),
                   ('BF16  ·  full fit',a['contrasts']['bf16_selected_minus_stock'],BF16)]
        right.axvline(0,color='#839099',linestyle='--',linewidth=.9)
        for i,(name,c,color) in enumerate(contrasts):
            y=2-i
            v=c['value']
            lo,hi=c['t95']
            right.errorbar(v,y,xerr=np.array([[v-lo],[hi-v]]),fmt='o',color=color,capsize=3,markersize=5)
            right.text(v,y+.18,f'{v:+.3f}',ha='center',color=color,fontsize=8)
        right.set_yticks([2,1,0],[c[0] for c in contrasts],fontsize=8.5)
        right.set_ylim(-.5,2.5)
        right.set_xlim(-1.2,2.65)
        right.grid(axis='x',color='#e4ebed',linewidth=.7)
        right.set_xlabel('Paired ΔFID400 with approximate 95% interval')
        fig.text(.072,.13,'Blue: native NVFP4.  Orange: BF16.  Open and filled markers distinguish independent timing sessions.',fontsize=8.5,color=DARK)
        fig.text(.072,.082,'Stock and full-fit native image features are reused in both sessions. Intervals use ten category-balanced paired deletions.',fontsize=8.5,color=DARK)
        for suffix in ('png','pdf'):
            fig.savefig(CROSS/('fid_latency400.'+suffix),dpi=180)
        plt.close(fig)


if __name__=='__main__':
    plot()
