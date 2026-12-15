"""Draw closed-loop paired effects directly from native episode replays."""
import json
import os
from pathlib import Path
from shutil import copyfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

task = Path(__file__).resolve().parents[2]
source = task/'runtime/edge-target-explore/ensemble-hug-exploratory-full/paired-sensitivity-and-quality.json'
groups = json.loads(source.read_bytes())['groups']
out = task/'results/evening-scorecard/closed-deployment'
hard=json.loads((out/'six-hard-hug-components.json').read_bytes())['metrics']['hdscore']
groups['full']['B_minus']['six-hard-mean']={'HD':{'delta':hard['delta'],'reconstruction_ci95':hard['ci95']}}
out.mkdir(exist_ok=True,parents=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'svg.fonttype':'none',
                     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False})
fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.75), width_ratios=[1.02,1.3])
base = 'anchor-bc-mean-joint-a33'
panels = [
    ('Against which reference?', [('Three BC heads','full','anchor-bc-mean-pure-control'),('Single proposer','full',base),('Six hard proposals','full','six-hard-mean'),('Native G2 expert','full','expert')]),
    ('Which episodes contribute?', [('All 436 episodes','full',base),('404 outside panel','remaining_404_scenes',base),
    ('253 on other reconstructions','outside_all_32_selection_reconstructions',base),
    ('163 outside both selections','outside_both_16_and_32_selection_reconstructions',base)])]
for axis,(title,items) in zip(axes,panels):
    for i,(label,group,reference) in enumerate(items):
        val = groups[group]['B_minus'][reference]['HD']
        x=val['delta'];lo,hi=val['reconstruction_ci95'];y=len(items)-i-1
        axis.plot([lo,hi],[y,y],lw=1.5,color='#275c72')
        axis.scatter(x,y,s=33,color='#126a80',edgecolors='white',linewidths=.45,zorder=3)
    axis.axvline(0,color='#707578',lw=.85,ls='--',zorder=0)
    axis.set(yticks=range(len(items)),yticklabels=[x[0] for x in reversed(items)],ylim=(-.55,len(items)-.40),xlim=(-.065,.110))
    axis.xaxis.set_major_locator(MultipleLocator(.05))
    axis.tick_params(axis='y',length=0,pad=4,labelsize=8)
    axis.tick_params(axis='x',length=2,labelsize=8)
    axis.spines['bottom'].set_color('#8a8d91')
    axis.set_title(title,loc='left',fontsize=10,fontweight='bold',pad=5)
    axis.set_xlabel('Difference in HUGSIM HD',fontsize=8)
fig.tight_layout(w_pad=1.2)
basepath=out/'final-b-closed-loop'
fig.savefig(basepath.with_suffix('.pdf'),bbox_inches='tight',metadata={'Creator':'Matplotlib','Title':'Closed-loop transfer of the six-proposer policy'})
fig.savefig(basepath.with_suffix('.svg'),bbox_inches='tight')
copyfile(basepath.with_suffix('.pdf'),task/'runtime/edge-closed-paper/source/figures/final-b-closed-loop.pdf')

