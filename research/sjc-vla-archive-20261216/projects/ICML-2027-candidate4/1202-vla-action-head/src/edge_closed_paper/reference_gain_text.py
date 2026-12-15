"""Render the native components and four actual adjacent-frame comfort evaluations."""
import json
from pathlib import Path
from shutil import copyfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

T=Path(__file__).resolve().parents[2]
SOURCE=T/'runtime/edge-closed-paper/source'
OUT=T/'results/evening-scorecard/closed-deployment'
d=json.loads((OUT/'reference-gain-components.json').read_bytes())
b=d['B_minus_same_six_v2_argmax']
a=d['A_minus_same_six_v1_argmax']
q=d['A_quarter_minus_A_hard']
e=b['decomposition_pp']
ec='two_frame_extended_comfort'
p=b['ec_score_decomposition_pp']
native=b['ec_native_replays']
assert d['population']==12146 and d['linked_pairs']==10040 and d['recordings']==44
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,(left,right)=plt.subplots(1,2,figsize=(7.45,2.6),gridspec_kw={'width_ratios':[1.34,1]},layout='constrained')
labels=['Multiplicative criteria','Progress','TTC','Lane keeping','History comfort','Two-frame comfort','Full ePDMS']
metrics=['multiplicative_gate','ego_progress','time_to_collision_within_bound','lane_keeping','history_comfort',ec,'overall']
left.axvline(0,c='#7e8994',lw=.7)
for i,field in enumerate(metrics):
    point=e[field];lo,hi=point['ci95']
    color='#0b6a74' if field==ec else '#152d47' if field=='overall' else '#8b583a'
    left.plot([lo,hi],[i,i],color=color,lw=1.5)
    left.scatter(point['mean'],i,s=24 if field=='overall' else 16,c=color,zorder=3)
left.set(yticks=range(len(labels)),yticklabels=labels,xlim=(-.2,.51),xticks=[-.2,0,.2,.4],xlabel='Change in full ePDMS (points)')
left.invert_yaxis()
left.spines[['top','right','left']].set_visible(False)
left.tick_params(axis='y',length=0)
left.set_title('Contribution to the score change',loc='left',fontweight='bold',fontsize=9)
matrix=np.array([[native[f'{i}{j}']['mean'] for j in range(2)] for i in range(2)])
colors=LinearSegmentedColormap.from_list('signed_teal',['#f1f4f5','#b8d9d6','#307b83'])
right.imshow(matrix,cmap=colors,vmin=83,vmax=88.5,aspect='auto')
right.set(xticks=[0,1],xticklabels=['Argmax','Reference'],yticks=[0,1],yticklabels=['Argmax','Reference'],
          xlabel='Readout at the previous frame',ylabel='Current frame')
right.tick_params(length=0)
for i in range(2):
    for j in range(2):
        right.text(j,i,f'{matrix[i,j]:.2f}%',ha='center',va='center',fontsize=12,color='#102f39')
right.set_title('Adjacent pairs passing comfort',loc='left',fontweight='bold',fontsize=9)
for ax in (left,right):
    ax.tick_params(labelsize=8)
for ext in ('pdf','png'):
    f=OUT/f'reference-gain-components.{ext}'
    fig.savefig(f,dpi=185,metadata={'Title':'Contribution of cross-frame comfort'} if ext=='pdf' else None)
copyfile(OUT/'reference-gain-components.pdf',SOURCE/'figures/reference-gain-components.pdf')
plt.close(fig)

def interval(z):
    return rf"${z['mean']:+.3f}\,[{z['ci95'][0]:.3f},{z['ci95'][1]:.3f}]$"
text=rf"""\paragraph{{Why is the gain over the raw score winners small?}}\label{{app:six_reference_gain}}
For each scene, write the official score as $GQ$, where $G$ is its product of multiplicative criteria and $Q$ its weighted mean of valid components. For two policies the change is exactly $\Delta G\,\overline{{Q}}+\overline{{G}}\,\Delta Q$. We expand the second term by component using each scene's actual denominator. This reproduces every original score in the comparisons to numerical precision. Intervals in Fig.~\ref{{fig:six_reference_gain}} resample the 44 original NAVTEST recordings.

With six independently generated v2 banks, choosing among near-best trajectories by proximity to the human reference increases the two-frame comfort pass rate from {native['00']['mean']:.2f}\% to {native['11']['mean']:.2f}\% across {d['linked_pairs']:,} adjacent pairs. This contributes {interval(e[ec])} to full ePDMS. The progress contribution is {interval(e['ego_progress'])}. Omitting cross-frame comfort and renormalizing the remaining components changes the full-population contrast to {interval(b['gain_without_extended_comfort'])}. Under v1, which weights single-frame comfort, the reference-choice effect over six independent argmaxes is {interval(a['decomposition_pp']['overall'])}. Progress contributes {interval(a['decomposition_pp']['ego_progress'])} to that difference.

\begin{{figure}}[htbp]\centering
\includegraphics[width=.94\linewidth]{{figures/reference-gain-components.pdf}}
\caption{{Six-bank v2 reference selection versus the same six raw score winners. Left, paired differences across all {d['population']:,} scenes. Each colored component uses its exact additive contribution to full ePDMS. The dark point gives their total. Right, the percentage of {d['linked_pairs']:,} adjacent pairs that pass native two-frame comfort when the frozen policies supply the indicated tracked trajectories. The off-diagonal cells exchange observations' readouts after both policies have run.}}\label{{fig:six_reference_gain}}
\end{{figure}}

We recomputed both diagonal cells from the saved 10 Hz simulated states at their original timestamps and matched every native comfort bit. The two mixed cells use the same metric on tracked trajectories from different policies. Averaging the two possible orders of exchanging current and preceding trajectories assigns {interval(p['current_plan'])} ePDMS to the current trajectory and {interval(p['previous_plan'])} to the preceding trajectory. On {b['identical_current_plans']:,} frames both policies submit exactly the same current command. Eighteen of their comfort decisions change with the preceding plan. All other recorded current-frame components agree on these requests. This localizes the measured gain to consistency between submissions. The evaluation replays logged traffic and does not measure live route completion.

Keeping v1 selection fixed and interpolating one quarter of the way toward the reference gives {q['left_score']:.3f} PDMS, against {q['right_score']:.3f} without interpolation. Its progress contribution is {interval(q['decomposition_pp']['ego_progress'])} and its time-to-collision contribution is {interval(q['decomposition_pp']['time_to_collision_within_bound'])}. The one-third v1 variant scores 93.993. The v1 results qualified the one-quarter variant for a full external evaluation.
"""
assert p['rows_identical_current_command_with_EC_flip']==18
(SOURCE/'reference-gain-components.tex').write_text(text)
