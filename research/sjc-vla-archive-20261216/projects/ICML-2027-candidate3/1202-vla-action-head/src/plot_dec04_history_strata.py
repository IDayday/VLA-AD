"""Plot the local replay versus streaming comparison over all five NAVTEST strata."""
import os
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
os.environ["MPLCONFIGDIR"]=str(ROOT/"cache/matplotlib")
sys.path.append("/mnt/workspace/Alpamayo/public/envs/alpasim-common/lib/python3.12/site-packages")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json


def main():
    source=ROOT/"evidence/resume-1204/world4-history-strata.json"
    data=json.loads(source.read_text())
    keys=("root","one_edge","two_edges","three_or_more_exact","three_or_more_discrepant","overall")
    labels=("Sequence start","One predecessor","Two predecessors",
            "3+ · exact comparisons","3+ · discrepant comparisons","All requests")
    rows=[data["by_history"].get(k,data["overall"]) for k in keys]
    y=np.arange(len(rows))[::-1]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.spines.left":False,"pdf.fonttype":42})
    fig,axes=plt.subplots(1,2,sharey=True,figsize=(9.2,3.25),gridspec_kw={"wspace":.29})
    fig.subplots_adjust(left=.282,right=.97,top=.83,bottom=.20)
    for ax,field,title,xlim,ticks in zip(axes,("physical_agreement","score"),
            ("Current command matches online (%)","Three-step minus online (ePDMS points)"),
            ((70,101.5),(-.96,.19)),((70,80,90,100),(-.8,-.6,-.4,-.2,0)),strict=True):
        for yi,r in zip(y,rows,strict=True):
            ref=r["paired"]["window-3_minus_online"][field]
            shift=1 if field=="physical_agreement" else 0
            value=100*(ref["difference"]+shift)
            low,high=100*(np.array(ref["ci95"])+shift)
            color="#174969" if yi else "#9e4831"
            ax.errorbar(value,yi,xerr=[[value-low],[high-value]],fmt="o",ms=5.5,
                        color=color,ecolor=color,elinewidth=1.45,capsize=2.5)
        ax.set_xlim(xlim);ax.set_xticks(ticks);ax.set_title(title,loc="left",fontsize=10,pad=12)
        ax.grid(axis="x",alpha=.28,linewidth=.7,zorder=0);ax.set_axisbelow(True)
        ax.tick_params(axis="y",length=0,pad=6)
        ax.axhline(.5,color="#a5afb2",linewidth=.7)
        ax.axvline(100 if field=="physical_agreement" else 0,color="#697275",lw=.9,ls="--",zorder=0)
        ax.set_ylim(-.55,5.55)
    axes[0].set_yticks(y,[f"{label}   ({r['requests']:,})" for label,r in zip(labels,rows,strict=True)])
    fig.suptitle("World4Scorer NAVTEST  ·  Three-step replay from the current four-frame request",
                 x=.038,ha="left",y=.975,fontsize=12,fontweight="bold")
    fig.text(.038,.03,"Parentheses give requests. Bars show paired 95% source-recording bootstrap intervals.",fontsize=8,color="#485459")
    directory=ROOT/"results/figures"
    for ext in ("pdf","png"):
        fig.savefig(directory/("three-step-replay-by-history."+ext),dpi=190)
    plt.close(fig)


if __name__=="__main__":
    main()
