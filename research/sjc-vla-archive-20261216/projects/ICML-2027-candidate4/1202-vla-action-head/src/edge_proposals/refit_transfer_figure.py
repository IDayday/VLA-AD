"""Plot the formal matched-score refit contrast on both single-stage and reactive evaluation."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

T=Path(__file__).resolve().parents[2]
ROOT=T/"runtime/edge-full-support"
PANEL=T.parent/"doc/work-output/1202-vla-action-head"
PUB=T/"delivery/post-freeze-evaluations"


def load(f):return json.loads(f.read_bytes())


def main():
    test=load(ROOT/"navtest-refit-followup-v1/complete.json")["protocols"]
    hard=load(ROOT/"navhard-refit-followup-v1/complete.json")["paired"]
    methods=("teacher-native-soft-mix","native-soft-mix","native-student")
    labels=("Teacher-action mix","Student-action mix","Student native only")
    colors=("#527488","#137568","#ab542b")
    fig,axes=plt.subplots(1,3,figsize=(8.9,2.75),sharey=True)
    fig.subplots_adjust(left=.168,right=.987,top=.74,bottom=.22,wspace=.21)
    for i,(ax,title) in enumerate(zip(axes,("NAVTEST PDMS","NAVTEST ePDMS","NavHard two-stage ePDMS"),strict=True)):
        for j,(m,color) in enumerate(zip(methods,colors,strict=True)):
            if i<2:
                v=("v1","v2")[i];raw=test[v]["comparisons"][m+"_minus_soft-teacher"]
                delta=raw["delta_points"];lo,hi=raw["bootstrap"]["source_recordings"]["interval95"]
            else:
                key=m+"_minus_soft-teacher";sgn=1
                if key not in hard:key="soft-teacher_minus_"+m;sgn=-1
                raw=hard[key];delta=sgn*raw["points"]["value"]
                bounds=raw["bootstrap"]["source_recordings"]["intervals95"]["value"];lo,hi=sorted(sgn*z for z in bounds)
            ax.errorbar(delta,2-j,xerr=np.array([[delta-lo],[hi-delta]]),fmt="o",color=color,ms=5.5,elinewidth=1.6,capsize=3)
        ax.set_title(title,fontsize=10,weight="bold")
        ax.axvline(0,color="#606755",linewidth=.95,ls=":")
        ax.set_xlabel("Change in score (points)",fontsize=9)
        ax.set_ylim(-.47,2.5);ax.set_yticks([2,1,0],labels=labels)
        ax.spines[["top","right","left"]].set_visible(False);ax.tick_params(axis="y",length=0,pad=4,labelsize=9)
        ax.tick_params(axis="x",labelsize=8);ax.grid(axis="x",color="#e2e5df",lw=.6);ax.set_axisbelow(True)
    fig.suptitle("Changing the supervision of the same frozen proposal generator",y=.94,fontsize=12,weight="bold")
    PUB.mkdir(exist_ok=True,parents=True);PANEL.mkdir(exist_ok=True,parents=True)
    fig.savefig(PUB/"score-refit-transfer.pdf",metadata={"CreationDate":None})
    fig.savefig(PANEL/"score-refit-transfer.svg")
    plt.close(fig)


if __name__=="__main__":main()
