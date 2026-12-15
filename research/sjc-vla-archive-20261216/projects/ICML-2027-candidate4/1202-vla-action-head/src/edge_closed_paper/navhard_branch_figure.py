"""Plot the matched changes in stage returns and follow-up weighting from real NavHard rows."""
import json
from pathlib import Path
from shutil import copyfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TASK=Path(__file__).resolve().parents[2]
OUTPUT=TASK/'results/evening-scorecard/closed-deployment'
paper=TASK/'runtime/edge-closed-paper/source'
data=json.loads((OUTPUT/'navhard-branch-effects.json').read_bytes())
assert (data['requests'],data['groups'],data['recordings'])==(5912,225,34)
contrasts=[
    ('v2-e40-a00 minus six-hard-mean','v2-only vs. joint scores','Hard execution in both policies'),
    ('human-v2-e40-a33 minus v2-e40-a00','One-third vs. zero interpolation','v2-only scores in both policies')]
terms=[
    ('first_stage_return','First-stage return','#4a8196','o'),
    ('followup_return_same_weights','Follow-up returns','#4a8196','o'),
    ('followup_weight_change','Follow-up weights','#a35a27','D'),
    ('overall','Total linked score','#273943','s')]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,axes=plt.subplots(1,2,figsize=(7.8,2.37),sharey=True)
for index,(axis,(key,title,subtitle)) in enumerate(zip(axes,contrasts,strict=True)):
    axis.axvline(0,color='#a5afb4',ls='--',lw=.9,zorder=0)
    axis.axhline(.52,color='#d6dce0',lw=.65,zorder=0)
    for j,(field,label,color,marker) in enumerate(terms):
        point=data['decomposition'][key][field]
        delta=point['difference'];lo,hi=point['ci95'];height=3-j
        axis.plot([lo,hi],[height,height],lw=1.7,color=color)
        axis.scatter([delta],[height],s=32,color=color,marker=marker,zorder=3,edgecolors='white',linewidths=.45)
        axis.annotate(f'{delta:+.2f}',(delta,height),xytext=(0,5),textcoords='offset points',ha='center',va='bottom',fontsize=7.5)
    axis.text(0,1.13,title,transform=axis.transAxes,fontsize=10,fontweight='bold')
    axis.text(0,1.04,subtitle,transform=axis.transAxes,fontsize=8,color='#394e5a')
    axis.set(xlim=(-5,5),ylim=(-.48,3.66),xticks=[-4,-2,0,2,4],yticks=[3,2,1,0])
    axis.set_yticklabels([x[1] for x in terms])
    axis.tick_params(axis='y',length=0,pad=4)
    axis.tick_params(axis='x',length=3,pad=2)
    axis.set_xlabel('Change in linked ePDMS (points)')
    for side in ('top','right','left'):
        axis.spines[side].set_visible(False)
    axis.spines['bottom'].set_color('#929ca1')
fig.subplots_adjust(left=.16,right=.985,bottom=.23,top=.80,wspace=.15)
for ext in ('pdf','svg','png'):
    name=OUTPUT/('navhard-branch-effects.'+ext)
    fig.savefig(name,bbox_inches='tight',dpi=150,metadata={'Title':'Linked NavHard score contributions'} if ext=='pdf' else None)
copyfile(OUTPUT/'navhard-branch-effects.pdf',paper/'figures/navhard-branch-effects.pdf')
