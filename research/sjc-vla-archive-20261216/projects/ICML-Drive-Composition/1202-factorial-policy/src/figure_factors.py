from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
a=json.loads((root/"results/analysis-main/summary.json").read_text())["session_cluster"]
b=json.loads((root/"results/partial-id-v2.json").read_text())["full"]
fig,axes=plt.subplots(1,2,figsize=(7.0,2.75),gridspec_kw={"width_ratios":[1,1.05]})
colors=["#147778","#b35432"]
labels=["SFT path\nSFT clock","RL path\nSFT clock","SFT path\nRL clock","RL path\nRL clock"]
for j,(table,methods) in enumerate([(a,["score.aa","score.ext_ba","score.ext_ab","score.bb"]),
                                     (b,["aa","ext_ba","ext_ab","bb"])]):
    xx=np.arange(4)+(j-.5)*.19
    vals=[100*table[m]["mean"] for m in methods]
    axes[0].plot(xx,vals,"o",color=colors[j],ms=5,label=["NAVTEST v1","NAVTEST v2"][j])
    for x,v in zip(xx,vals):axes[0].text(x,v+(.32 if j==0 else -.56),f"{v:.1f}",ha='center',fontsize=7,color=colors[j])
axes[0].set(xticks=np.arange(4),xticklabels=labels,ylim=(82,92.5),ylabel="Official score (points)")
axes[0].legend(frameon=False,fontsize=7,loc="upper left",ncol=2,handlelength=1)
axes[0].set_title("Matched path and clock exchanges",fontsize=10,loc="left",weight="bold")
for j,(table,keys) in enumerate([(a,["score.arc5.geometry","score.arc5.timing","score.net"]),
                                 (b,["geometry","clock",None])]):
    for i,k in enumerate(keys):
        if k is None:
            from analyze import summarize
            import pandas as pd
            raw=root/"results/v2/dlc-qwen-test-20261122"
            f=pd.read_csv(raw/"aa.csv.gz");g=pd.read_csv(raw/"bb.csv.gz")
            v=summarize(pd.DataFrame({"delta":g.score-f.score}),f.log_name.str.replace(r"_\d+_\d+$","",regex=True))["delta"]
        else:v=table[k]
        v,lo,hi=[100*v[z] for z in ("mean","lo","hi")]
        axes[1].errorbar(v,2-i+(.12 if j==0 else -.12),xerr=[[v-lo],[hi-v]],fmt="o",color=colors[j],ms=4,capsize=2,lw=1.25)
axes[1].axvline(0,color="#56606a",lw=.7);axes[1].set(yticks=[0,1,2],yticklabels=["Total","Clock","Path"],ylim=(-.5,2.5),xlabel="Paired contribution (points)")
axes[1].set_title("Which change carries the score?",fontsize=10,loc="left",weight="bold")
for ax in axes:
    ax.spines[["right","top"]].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.grid(axis="y" if ax==axes[0] else "x",alpha=.18)
fig.tight_layout(w_pad=1.6)
for ext in ("pdf","png"):
    fig.savefig(root/("paper/figs/factors."+ext),bbox_inches="tight",dpi=180)
