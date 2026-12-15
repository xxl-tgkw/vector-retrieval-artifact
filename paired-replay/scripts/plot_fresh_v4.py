"""Draw the within-seed cumulative work contrasts, including both refresh rounds."""
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
ROOT=Path(__file__).resolve().parents[1]
rows=json.loads((ROOT/'results/fresh-v4-ledgers.json').read_text())
mpl.rcParams.update({'font.size':8,'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':0.55})
fig,axes=plt.subplots(1,2,figsize=(7.05,1.92))
for ax,city,label in zip(axes,['tlc','divvy'],['New York taxis (100k)','Chicago bicycles (1M)']):
    for i in (2,4):ax.axvspan(i-.12,i+.12,color='#e8edf0',lw=0,zorder=0)
    ax.axhline(0,color='#404953',lw=.8,ls='--')
    for seed,color,marker in zip(range(3),['#006e82','#bf571c','#493879'],['o','s','^']):
        a,b=[next(r for r in rows if r['city']==city and r['order']=='observed' and r['rule']=='margin' and r['seed']==seed and r['policy']==pol) for pol in ['ivf_fixed','ivf_rebuilt']]
        assert a['valid'] and b['valid']
        diff=np.cumsum([y['C']-x['C'] for x,y in zip(a['events'],b['events'])])/1000
        assert abs(diff[-1]*1000-b['C']+a['C'])<1e-7
        ax.plot(range(1,6),diff,marker=marker,color=color,lw=1.35,ms=4.0,label=f'Seed {seed}',clip_on=False)
    ax.set(xlim=(.86,5.14),xticks=range(1,6),xlabel='Update round',ylabel='Cumulative ΔC (s)')
    ax.set_title(label,fontsize=9,fontweight='bold',pad=3)
    ax.tick_params(length=2,pad=2)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.set_ylim(*((-.037,.34) if city=='tlc' else (-1.35,1.02)))
    ax.grid(axis='y',alpha=.25,lw=.45)
axes[0].legend(ncol=3,fontsize=7,frameon=False,loc='upper left',handlelength=1.2,columnspacing=1,borderaxespad=.1)
fig.subplots_adjust(left=.097,right=.99,bottom=.21,top=.86,wspace=.36)
fig.savefig(ROOT/'assets/fresh_v4_cost.pdf',metadata={'CreationDate':None,'ModDate':None})
