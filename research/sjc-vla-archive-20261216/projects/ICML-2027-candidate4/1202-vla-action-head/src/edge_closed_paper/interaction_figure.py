"""Compare the same final interpolation across one and six learned proposal sets."""
import json
from pathlib import Path
from shutil import copyfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TASK=Path(__file__).resolve().parents[2]
OUT=TASK/'results/evening-scorecard/closed-deployment'
nav=json.loads((OUT/'one-six-interpolation-interaction.json').read_bytes())['native']
wod=json.loads((TASK/'runtime/edge-external/proposal-ensemble-exact-cpu/WOD/factorial-479.json').read_bytes())
human=wod['official_native_category_results']['paired']['paired_effects']
assert wod['official_native_category_results']['paired']['frames']==479
panels={}
for key,title in [('v1','NAVSIM v1 PDMS'),('v2','NAVSIM v2 ePDMS')]:
    d=nav[key]['outcomes']['score']
    panels[title]=[d['one'],d['six']]
panels['Waymo RFS']=[{'delta':human[k]['delta_RFS'],'ci95':human[k]['ci95']} for k in ('pullback_at_single','pullback_at_six')]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,axes=plt.subplots(1,3,figsize=(8,2.22))
colors=['#286078','#a9582b']
for i,(ax,(title,vals)) in enumerate(zip(axes,panels.items())):
    ax.axvline(0,ls='--',lw=.8,color='#898d8e',zorder=0)
    for j,item in enumerate(vals):
        y=1-j; x=item['delta'];lo,hi=item['ci95']
        ax.plot([lo,hi],[y,y],color=colors[j],lw=1.8)
        ax.scatter([x],[y],s=37,marker=['o','D'][j],color=colors[j],zorder=3,edgecolors='white',linewidths=.4)
        ax.annotate(f'{x:+.3f}',(x,y),xytext=(0,8),textcoords='offset points',ha='center',fontsize=8)
    ax.set_title(title,fontsize=10,fontweight='bold',loc='left',pad=7)
    ax.set_ylim(-.5,1.65);ax.set_yticks([0,1],['Six heads','One head'] if i==0 else [])
    if i<2:ax.set_xlim(-.76,.88);ax.set_xticks([-.5,0,.5])
    else:ax.set_xlim(-.08,.54);ax.set_xticks([0,.2,.4])
    ax.set_xlabel('Change in points',fontsize=8)
    for s in ['top','left','right']:ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color('#a8acad');ax.tick_params(axis='y',length=0);ax.tick_params(axis='x',length=2,labelsize=8)
fig.tight_layout(w_pad=1.5)
stem=OUT/'interpolation-after-one-or-six'
fig.savefig(stem.with_suffix('.pdf'),bbox_inches='tight',metadata={'Creator':'Matplotlib','Title':'Interpolation after proposal selection'})
fig.savefig(stem.with_suffix('.svg'),bbox_inches='tight')
copyfile(stem.with_suffix('.pdf'),TASK/'runtime/edge-closed-paper/source/figures'/stem.with_suffix('.pdf').name)

