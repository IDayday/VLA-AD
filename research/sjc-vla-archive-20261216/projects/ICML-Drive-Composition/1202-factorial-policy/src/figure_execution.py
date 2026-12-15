"""Compare the same policy's effect on continuous jerk in distinct execution settings."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
def obj(p):return json.loads((root/p).read_text())
track=obj('results/motion-quality/summary.json')['tracker_p95_abs_long_jerk']
cross=obj('results/motion-quality/qwen-cross/summary.json')['jerk95']
pace=obj('results/motion-quality/qwen-native-pace/summary.json')['jerk95']
rows=[('Supervised clock on RL route','ba','h81-a1',cross),
      ('Supervised pace at RL distance','bba','pace81-a1',pace),
      ('Measured-speed cubic clock','anchored','clock81-a1',track),
      ('Free cubic clock','free_clock','clock81-a1',track),
      ('Local speed retiming','retime','clock81-a1',track),
      ('Projected two-head update','low','projection81-a1',track)]
confirmation_path=root/"logs/hug/confirm48-b1/confirmatory-summary.json"
confirmation=json.loads(confirmation_path.read_bytes()) if confirmation_path.exists() else None
fig,(a,b)=plt.subplots(1,2,figsize=(7.3,2.7),sharey=True)
for i,(label,k,panel,source) in enumerate(rows[::-1]):
    j=source.get(k+'_delta')
    if j:
        a.errorbar(j['mean'],i,xerr=[[j['mean']-j['lo']],[j['hi']-j['mean']]],fmt='o',color='#137875',capsize=2)
    result=obj(f'logs/hug/{panel}/source-domain-sensitivity.json')['arms'][k]['overall']['metrics']['p95_abs_jerk_mps3']
    v=result['delta'];lo,hi=result['source_group_ci']
    offset=.10 if confirmation else 0.
    b.errorbar(v,i+offset,xerr=[[v-lo],[hi-v]],fmt='s',color='#b05737',capsize=2,
               label="81 initial" if confirmation and i==0 else None)
    if confirmation and k in ("ba","anchored"):
        result=confirmation["comparisons"][k+"_minus_bb"]["full_episode"]["p95_abs_jerk_mps3"]
        v=result["mean"];lo,hi=result["source_group_ci"]
        b.errorbar(v,i-.20,xerr=[[v-lo],[hi-v]],fmt='^',mfc='white',mec='#44415e',
                   ecolor='#44415e',capsize=2,label="48 new configurations" if k=="ba" else None)
if confirmation:
    handles,labels=b.get_legend_handles_labels()
    a.legend(handles,labels,title="Closed-loop cohorts",loc="lower right",
             fontsize=6.4,title_fontsize=6.8,frameon=False,ncol=1)
a.set_yticks(range(len(rows)),[r[0] for r in rows[::-1]],fontsize=8)
for ax,title in [(a,'Four-second tracking'),(b,'Repeated closed-loop driving')]:
    ax.axvline(0,color='grey',lw=.8);ax.set_title(title,fontsize=10,loc='left',weight='bold')
    ax.grid(axis='x',alpha=.15);ax.spines[['top','right']].set_visible(False)
    ax.set_xlabel('Change in jerk (m/s³)',fontsize=8);ax.tick_params(axis='x',labelsize=7)
fig.tight_layout(w_pad=1.5)
for ext in ('png','pdf'):fig.savefig(root/('paper/figs/execution.'+ext),dpi=180,bbox_inches='tight')
