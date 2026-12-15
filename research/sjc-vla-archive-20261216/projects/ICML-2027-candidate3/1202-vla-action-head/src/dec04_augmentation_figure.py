"""Plot the exact NavHard score decomposition for the two frozen input protocols."""
import os
import sys
import numpy as np
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
os.environ.setdefault("MPLCONFIGDIR",str(ROOT/"cache/matplotlib"))
sys.path.append("/mnt/workspace/Alpamayo/public/envs/alpasim-common/lib/python3.12/site-packages")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    source=ROOT/"evidence/resume-1204/navhard-augmentation-components.json"
    raw=read(source)["paired"]
    fig,ax=plt.subplots(figsize=(7.65,3.37),layout="constrained")
    keys=["score","first_stage","second_stage_outcomes","second_stage_weights"]
    labels=["Official two-stage score","First-stage score","Continuation outcomes","Continuation weights"]
    for shift,mode,label,color,marker in ((.13,"request","Independent four-frame request","#17665e","o"),
                                          (-.13,"online","Persistent previous command","#984520","s")):
        data=raw[f"am-joint-synthetic_both-{mode}__am-base-{mode}"]["recording"]
        means=np.array([data[k]["points"] for k in keys])
        lo,hi=np.array([data[k]["ci95"] for k in keys]).T
        ax.errorbar(means,np.arange(4)[::-1]+shift,xerr=np.stack([means-lo,hi-means]),fmt=marker,
                    color=color,markersize=6.2,elinewidth=1.5,capsize=3,label=label)
    ax.axvline(0,lw=1,ls=":",color="#505d60")
    ax.set(yticks=np.arange(4)[::-1],yticklabels=labels,xlabel="Change in NavHard two-stage ePDMS (points)",ylim=(-.55,3.5))
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.24),ncol=2,frameon=False,fontsize=9)
    ax.grid(axis="x",lw=.6,color="#dfe2df");ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False);ax.spines["right"].set_visible(False)
    folder=ROOT/"results/figures"
    png=folder/"navhard-augmentation-components.png";pdf=png.with_suffix(".pdf")
    fig.savefig(png,dpi=175)
    fig.savefig(pdf,metadata={"CreationDate":None,"ModDate":None,"Author":"Anonymous Authors"})
    plt.close(fig)
    atomic_json(pdf.with_suffix(".json"),{"status":"PASS","source":sha(source),"png":sha(png),"pdf":sha(pdf),
                            "uncertainty":"95% paired source-recording bootstrap intervals from 34 source recordings"})


if __name__=="__main__":main()
