"""Plot ordinary SANA physical-head deployment and paired FID contrasts on two held-out cohorts."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from verify_flux_prompt_gain import ROOT, digest, read, require

SANA = ROOT / 'results/sana'
ORDINARY = SANA / 'anchored_physical_head_v1/reference_reconciliation'
PAIRED = SANA / 'paired_physical_head400_v1'
ARMS = {'stock': ('Released head', 'o', '#536370'), 'matched': ('FID120 head', 's', '#4576a0'),
        'anchored': ('FD520 head', 'D', '#b66629')}


def verified(directory):
    end = directory / 'completion.json'
    require((directory/'verified.sha256').read_text().split() == [digest(end), str(end.relative_to(ROOT))]
            and read(end)['result'] == digest(directory/'result.json'), 'Different verified study')
    result = read(directory / 'result.json')
    require(result['n'] == 400, 'Expected 400 prompts per study')
    return result


def plot():
    ordinary, common = verified(ORDINARY), verified(PAIRED)
    clock = SANA/'anchored_physical_head_v1/confirm400/clock.json'
    require(ordinary['original_clock'] == digest(clock) and common['clock'] is None, 'Unexpected timing source')
    times = ordinary['median_seconds']
    require(times == read(clock)['median_seconds'] and set(times) == ARMS.keys(), 'Different three-arm clock')
    with plt.rc_context({'font.family':'DejaVu Sans', 'font.size':10, 'pdf.fonttype':42, 'axes.spines.top':False,
                         'axes.spines.right':False,'axes.edgecolor':'#aab9c1','text.color':'#203440',
                         'axes.labelcolor':'#203440','xtick.color':'#334b58','ytick.color':'#334b58'}):
        fig,(left,right) = plt.subplots(1,2,figsize=(11.6,4.6),gridspec_kw={'width_ratios':[1,1.25]})
        fig.subplots_adjust(left=.075,right=.98,top=.78,bottom=.26,wspace=.47)
        fig.text(.075,.92,'SANA-1.6B physical output heads',fontsize=17,fontweight='bold')
        fig.text(.075,.852,'Two held-out MJHQ cohorts of 400 prompts each   ·   1024 × 1024   ·   20 denoising steps   ·   RTX 5090',fontsize=10)
        left.set_title('Ordinary deployment',loc='left',fontweight='bold',fontsize=12,pad=10)
        for arm,(name,marker,color) in ARMS.items():
            left.scatter(times[arm],ordinary['fids'][arm],s=60,marker=marker,label=name,color=color,zorder=3)
        med = np.median(list(times.values()))
        half = max(.004,1.5*np.ptp(list(times.values())))
        left.set_xlim(med-half,med+half)
        left.set_ylim(min(ordinary['fids'].values())-.15,max(ordinary['fids'].values())+.20)
        left.set_xlabel('Median seconds per image'); left.set_ylabel('FID400')
        left.grid(color='#e3e9ed',linewidth=.7)
        left.legend(frameon=False,loc='upper left',fontsize=8.5,ncol=1)
        right.set_title('Within-cohort differences',loc='left',fontweight='bold',fontsize=12,pad=10)
        keys = ('anchored_minus_matched','matched_minus_stock','anchored_minus_stock')
        labels = ('FD520 – FID120','FID120 – released','FD520 – released')
        right.axvline(0,color='#748792',linestyle='--',linewidth=.9)
        for report,name,offset,marker,color in [(ordinary,'Ordinary',.11,'o','#4576a0'),(common,'Shared prefix',-.11,'D','#ad642a')]:
            for i,key in enumerate(keys):
                val = report['contrasts'][key]
                lo,hi = val['t95']
                x = val['value']
                right.errorbar(x,2-i+offset,xerr=np.array([[x-lo],[hi-x]]),fmt=marker,color=color,
                               markersize=4.5,capsize=3,linewidth=1.2,label=name if i==0 else None)
        right.grid(axis='x',color='#e3e9ed',linewidth=.7)
        right.set_yticks([2,1,0],labels,fontsize=9); right.set_ylim(-.5,2.65)
        right.set_xlabel('Paired ΔFID400 with approximate 95% interval')
        right.legend(frameon=False,loc='upper left',fontsize=8.5,ncol=2)
        fig.text(.075,.12,'Ordinary timing uses one interleaved session with 10 measured batch-one calls per head.',fontsize=9)
        fig.text(.075,.066,'Shared-prefix FID uses a separate set of 400 prompts and exact replay of the stock terminal latent and RGB.',fontsize=9)
        for ext in ('png','pdf'):
            fig.savefig(PAIRED / ('ordinary_and_paired_fid400.'+ext),dpi=180)
        plt.close(fig)


if __name__=='__main__':
    plot()
