"""Render prefix costs from the supplied two-city public replay ledger."""
import csv
import math
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "exploratory/scale_readers/pairs.csv"


def plot():
    """Read the published ledger. Recompute the crossings before rendering."""
    with SOURCE.open() as f:
        rows = [r for r in csv.DictReader(f) if r['origin']=='v4'
                and r['size']=='1000000' and r['city']=='divvy']
    xs = list(range(128,1025,128))
    data = {(int(r['seed']),int(r['requests_per_update'])):r for r in rows}
    expected = {(seed,n) for seed in range(3) for n in xs}
    if set(data) != expected or len(rows) != len(expected):
        raise ValueError('Expected 24 unique Chicago 1M primary pairs in pairs.csv')
    for seed in range(3):
        offset = None
        for n in xs:
            r = data[seed,n]
            c, cv, added, saved = (float(r[k]) for k in
                ('delta_C_ms','delta_CV_ms','added_update_ms','saved_search_ms'))
            if r['both'] not in ('True','False') or not all(map(math.isfinite, (c,cv,added,saved))):
                raise ValueError(f'Invalid entry at {seed=}, {n=}')
            if not math.isclose(c, added-saved, abs_tol=1e-7):
                raise ValueError(f'Cost mismatch at {seed=}, {n=}')
            if offset is None:
                offset=cv-c
            if not math.isclose(offset,cv-c,abs_tol=1e-7):
                raise ValueError(f'Calibration cost changed across prefixes in seed {seed}')
        first = []
        for field in ('delta_C_ms','delta_CV_ms'):
            first.append(next((n for n in xs if data[seed,n]['both']=='True'
                               and float(data[seed,n][field])<0),None))
        print(f"seed {seed}   first saving C {first[0]}   C+V {first[1]}   delta V {offset:+.3f} ms")
    mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none',
                         'svg.hashsalt':'prefix-cost','axes.unicode_minus':True})
    w,h=504,156
    fig=plt.figure(figsize=(w/72,h/72))
    ax=fig.add_axes([0,0,1,1],xlim=(0,w),ylim=(h,0))
    ax.axis('off')
    ink,slate='#162F44','#425766'
    teal,orange='#00616B','#903C0D'
    edge='#C3CFD5'
    def text(x,y,s,size=8.0,c=ink,weight='normal',ha='center'):
        ax.text(x,y,s,fontsize=size,color=c,ha=ha,va='center',fontweight=weight)
    def rect(l,t,width,height,fc,ec='none',lw=.6):
        ax.add_patch(Rectangle((l,t),width,height,fc=fc,ec=ec,lw=lw))
    text(2,8,'Test requests per update',9,ink,'bold','left')
    for x,c,label in [(171,'#CAEAE7','Rebuilt costs less'),(283,'#F9DECB','Fixed costs less'),
                       (388,'#E5E9ED','Recall target missed')]:
        rect(x,3.8,9,9,c)
        text(x+13,8,label,7.7,slate,'normal','left')
    left=85
    col=(w-left-1)/8
    text(22,26,'Seed',8.3,ink,'bold')
    text(61,26,'Cost',8.3,ink,'bold')
    for i,n in enumerate(xs):
        text(left+col*(i+.5),26,f'{n:,}',8.3,ink,'bold')
    for seed in range(3):
        top=35+41*seed
        text(22,top+18.6,str(seed),9.0,ink,'bold')
        for j,field in enumerate(('delta_C_ms','delta_CV_ms')):
            y=top+j*19
            text(61,y+9,'C' if j==0 else 'C + V',8.0,slate,'bold')
            for i,n in enumerate(xs):
                row=data[seed,n]
                v=float(row[field])
                if row['both']!='True':
                    bg,fg,label='#E5E9ED',slate,'—'
                elif v<0:
                    bg,fg,label='#CAEAE7',teal,f'−{abs(v):,.0f}'
                else:
                    bg,fg,label='#F9DECB',orange,f'+{v:,.0f}'
                rect(left+i*col+.65,y,col-1.3,17.8,bg)
                text(left+col*(i+.5),y+9.0,label,8.1,fg)
        if seed<2:
            ax.plot([1,82],[top+38.5]*2,color=edge,lw=.55)
    output=ROOT/'assets/prefix_costs.pdf'
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
    print('Saved',output)


if __name__=='__main__':
    plot()
