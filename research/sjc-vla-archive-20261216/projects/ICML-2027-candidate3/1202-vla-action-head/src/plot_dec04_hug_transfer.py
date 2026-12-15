"""Plot paired closed-loop effects of the two frozen streaming strengths on HUGSIM."""
import os
import sys
import numpy as np

from residual_panel import ROOT,read,sha

os.environ["MPLCONFIGDIR"]=str(ROOT/"cache/matplotlib")
sys.path.append("/mnt/workspace/Alpamayo/public/envs/alpasim-common/lib/python3.12/site-packages")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    folder=ROOT/"evidence/resume-1204/hug-online/full"
    result=read(folder/"RELEASE.json");cover=read(folder/"COVERAGE.json")
    if (result["coverage"]["sha256"]!=sha(folder/"COVERAGE.json") or result["status"]!="PASS" or
            cover["episodes"]!=6540 or result["all"]["sets"]!=2180):
        raise ValueError("HUGSIM full paired coverage is required")
    groups=[("All reconstructions",result["all"]),*sorted(result["per_domain"].items())]
    titles={"kitti360":"KITTI-360","kitti-360":"KITTI-360","nuscenes":"nuScenes","pandaset":"PandaSet","waymo":"Waymo"}
    fig,ax=plt.subplots(figsize=(8,3.35))
    fig.subplots_adjust(left=.34,right=.95,top=.77,bottom=.19)
    plt.rcParams.update({"pdf.fonttype":42})
    n=len(groups)
    ticks=np.arange(n)[::-1]
    for arm,color,off,marker,name in [("online-001","#006c63",.115,"o","Online, beta=.01"),("online-004","#b45328",-.115,"s","Online, beta=.04")]:
        point=np.array([v["paired_delta_vs_tracked"][arm]["hdscore"] for _,v in groups])
        ci=np.array([v["paired_95ci_vs_tracked"][arm]["hdscore"] for _,v in groups]).T
        ax.errorbar(point,ticks+off,xerr=[point-ci[0],ci[1]-point],fmt=marker,ms=4.3,color=color,elinewidth=1.2,capsize=2.4,label=name)
    ax.axvline(0,color="#53606a",ls="--",lw=.9);ax.grid(axis="x",alpha=.22);ax.set_axisbelow(True)
    ax.axhline(n-1.5,color="#e1e6e8",lw=.8);ax.set_ylim(-.45,n-.40)
    ax.set_yticks(ticks,[f"{titles.get(k.lower(),k)}  ({v['clusters']} sites)" for k,v in groups])
    ax.set_xlabel("Paired HD-Score difference from the same head without memory",fontsize=9)
    ax.set_title("Issued-plan memory in zero-shot closed-loop HUGSIM",loc="left",fontsize=11)
    ax.tick_params(labelsize=8.7)
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,ncol=2,frameon=False,loc="upper center",bbox_to_anchor=(.655,.99),fontsize=8.2)
    ax.spines[["top","right","left"]].set_visible(False);ax.tick_params(axis="y",length=0)
    for ext in ("png","pdf"):fig.savefig(ROOT/"results/figures"/("hug-online-zero-shot."+ext),dpi=180)
    plt.close(fig)


if __name__=="__main__":main()
