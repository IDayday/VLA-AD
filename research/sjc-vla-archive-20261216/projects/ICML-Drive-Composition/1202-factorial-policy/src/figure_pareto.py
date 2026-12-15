from pathlib import Path
import json
import os
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
v=[]
for vers in (1,2):
    scores={}
    for bank in ("clock", "projection"):
        f=root/f"results/projection/{bank}-v{vers}-test/acceptance.json"
        if f.exists():
            scores.update({k:r["value"] for k,r in json.loads(f.read_text())["arm_metrics"].items()})
    v.append(scores)
both=set(v[0])&set(v[1])
labels={"aa":"Supervised","bb":"RL","low":"Projected update","high":"Residual only","rlsmooth":"Pose cubic",
        "anchored":"Anchored clock","free_clock":"Free clock","retime":"Local retiming","uniform":"Uniform progress",
        "constant_accel":"Quadratic clock","mid":"Midpoint","posavg":"Position average","endpoint":"Endpoint update"}
# Show true dominance against the two native heads and all implementable policies.
shown=[k for k in labels if k in both]
fig,ax=plt.subplots(figsize=(6.5,2.9))
colors={key:("#b65c39" if key in ("aa","bb") else "#147778" if key in ("anchored","free_clock","constant_accel","retime","uniform") else "#526185") for key in labels}
from matplotlib.lines import Line2D
for i,k in enumerate(shown):
    x,y=[s[k] for s in v]
    ax.scatter(x,y,s=24,color=colors[k],marker=("s" if k in ("aa","bb") else "o"))
    # Numbered look-up key avoids obscuring nearly coincident filters.
    shifts={"free_clock":(4,-8),"anchored":(5,8),"constant_accel":(-8,-9),"low":(-7,5),"posavg":(-9,-8),"retime":(4,-7),"rlsmooth":(6,4)}
    ax.annotate(str(i+1),(x,y),xytext=shifts.get(k,(3,4)),textcoords="offset points",fontsize=7)
ax.set_xlabel("NAVTEST v1 PDMS");ax.set_ylabel("NAVTEST v2 ePDMS")
ax.grid(alpha=.16);ax.spines[["top","right"]].set_visible(False)
fig.subplots_adjust(left=.11,bottom=.2,right=.6,top=.94)
for i,k in enumerate(shown):
    col=i//7; row=i%7
    fig.text(.64+col*.175,.91-.11*row,f"{i+1}. {labels[k]}",fontsize=7.4,color=colors[k])
for ext in ("png","pdf"):fig.savefig(root/("paper/figs/controls."+ext),bbox_inches="tight",dpi=200)
