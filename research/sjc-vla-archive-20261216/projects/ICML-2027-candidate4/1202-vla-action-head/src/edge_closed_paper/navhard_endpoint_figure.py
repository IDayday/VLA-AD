"""Display one actual follow-up roster chosen using changes in branch weights only."""
import json
from pathlib import Path
from shutil import copyfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

TASK=Path(__file__).resolve().parents[2]
OUT=TASK/'results/evening-scorecard/closed-deployment'
case=json.loads((OUT/'navhard-tracked-endpoints.json').read_bytes())['illustrative_case']
policies=[('v2_hard','v2 only','#086d77'),('joint_hard','Joint scores','#ab572a')]
v,j=[case[p[0]] for p in policies]
assert v['followup_tokens']==j['followup_tokens'] and v['starts_in_parent']==j['starts_in_parent']
starts=np.asarray(v['starts_in_parent'])
ordered=np.argsort(-np.maximum(v['official_weights'],j['official_weights']),kind='stable')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,(left,right)=plt.subplots(1,2,figsize=(7.7,2.72),gridspec_kw={'width_ratios':[1.12,1]})
chosen=ordered[:3]
for k,i in enumerate(chosen,1):
    x,y=starts[i]
    left.scatter(x,y,c='#485564',s=26,marker='o',zorder=3)
    left.annotate('Start '+str(k),(x,y),xytext=((-16,8) if k==3 else (-22,-14)),
                  textcoords='offset points',fontsize=7.6)
for order,(arm,name,color) in enumerate(policies):
    item=case[arm]
    submitted=np.asarray(item['submitted_local'])[-1]
    tracked=np.asarray(item['tracked_endpoint'])
    left.plot([submitted[0],tracked[0]],[submitted[1],tracked[1]],ls='--',lw=1.1,color=color)
    left.scatter(*submitted,c=color,marker='D',s=32,zorder=4)
    left.scatter(*tracked,c=color,marker='x',s=37,zorder=4)
    left.annotate(name,submitted,xytext=(0,7),textcoords='offset points',fontsize=8,color=color,ha='left')
    weights=np.array(item['official_weights'])
    height=np.r_[weights[chosen],weights[ordered[3:]].sum()]
    shift=(-.19,.19)[order]
    rect=right.bar(np.arange(4)+shift,height,width=.36,color=color,label=name)
    right.bar_label(rect,labels=[f'{x:.2f}' for x in height],padding=2,fontsize=7)
left.set(xlim=(31.2,33.8),ylim=(-2.82,-1.50),xlabel='Forward position (m)',ylabel='Left position (m)')
left.set_aspect('equal',adjustable='box')
left.set_title('Four-second endpoints',loc='left',fontsize=10,fontweight='bold')
left.grid(alpha=.2,linewidth=.6)
right.set(ylim=(0,1.08),xticks=range(4),xticklabels=['Start 1','Start 2','Start 3',f'Other {len(starts)-3}'],ylabel='Official follow-up weight')
right.set_title('Weight assigned to each follow-up',loc='left',fontsize=10,fontweight='bold')
right.legend(frameon=False,loc='upper right',fontsize=7.6)
left.text(.025,.015,'Diamond: submitted    Cross: tracked',transform=left.transAxes,fontsize=7,
          bbox={'facecolor':'white','edgecolor':'none','alpha':.82,'pad':1})
for axis in (left,right):
    for edge in ('top','right'):axis.spines[edge].set_visible(False)
    for edge in ('bottom','left'):axis.spines[edge].set_color('#9aa4a9')
fig.tight_layout(w_pad=2.)
for suffix in ('pdf','svg','png'):
    path=OUT/('navhard-endpoint-example.'+suffix)
    fig.savefig(path,dpi=160,bbox_inches='tight')
copyfile(OUT/'navhard-endpoint-example.pdf',TASK/'runtime/edge-closed-paper/source/figures/navhard-endpoint-example.pdf')
