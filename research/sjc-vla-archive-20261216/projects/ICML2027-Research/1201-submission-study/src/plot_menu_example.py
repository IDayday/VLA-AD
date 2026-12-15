"""Plot observed controls and complete native HUGSIM outcomes for a predeclared development example."""
import os
from pathlib import Path
from study_common import TASK,load
os.environ.setdefault("MPLCONFIGDIR",str(TASK/"tmp/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np


def main():
    ident="m-36ad052f32ae-near"
    with np.load(TASK/"inputs/cross-acquisition"/(ident+".npz")) as z:
        paths=z["local"][z["alias"]]
    old=load(TASK/"results/hug/development"/(ident+".json"))
    new=load(TASK/"results/nuscenes/cross-hug/six-world"/(ident+".json"))
    y=np.concatenate((np.asarray(old["methods"]["exhaustive"]["values"])[:,old["alias"]],new["values"]),axis=1)
    assert y.shape==(6,10) and paths.shape==(10,17,3)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False})
    fig,(motion,outcome)=plt.subplots(1,2,figsize=(7.02,2.36),gridspec_kw={"width_ratios":[1,1.52]},layout="constrained")
    ts=np.arange(17)*.25
    for i,p in enumerate(paths):
        color="#6691ad" if i<8 else "#aa4a2d" if i==8 else "#633a6a"
        motion.plot(ts,p[:,0],color=color,linewidth=(1.2 if i<8 else 1.8),alpha=(.64 if i<8 else 1),
                    label="Qwen (8)" if i==0 else "Alpamayo A" if i==8 else "Alpamayo B" if i==9 else None)
    motion.set(xlabel="Time after decision (s)",ylabel="Ego forward displacement (m)",xticks=range(5),xlim=(0,4))
    motion.legend(loc="upper left",frameon=False,fontsize=7,handlelength=1.4)
    motion.grid(axis="y",color=".91",linewidth=.6)
    motion.set_title("Tracked native plans",loc="left",fontweight="semibold",fontsize=9)
    outcome.imshow(y,cmap=ListedColormap(["#e4edf1","#8a4433"]),vmin=0,vmax=1,aspect="auto",interpolation="nearest")
    outcome.set_xticks(np.arange(10),["Q1","Q2","Q3","Q4","Q5","Q6","Q7","Q8","A","B"],fontsize=7)
    outcome.set_yticks(range(6),["Brake 2.0","Brake 0.8","Cruise","Accelerate 1.2","Accelerate, brake","Brake, accelerate"],fontsize=7)
    outcome.set_xticks(np.arange(10)-.5,minor=True)
    outcome.set_yticks(np.arange(6)-.5,minor=True)
    outcome.grid(which="minor",color="white",linewidth=.7)
    outcome.axvline(7.5,color="#191c20",linewidth=1)
    outcome.tick_params(which="both",length=0)
    for w in range(6):
        for a in range(10):
            outcome.text(a,w,"F" if y[w,a] else "P",ha="center",va="center",fontsize=6.6,
                         color="#ffffff" if y[w,a] else "#24404f")
    for spine in outcome.spines.values():spine.set_visible(False)
    outcome.set_title("Native outcome in each traffic intervention",loc="left",fontweight="semibold",fontsize=9)
    folder=TASK/"paper/figures"
    folder.mkdir(parents=True,exist_ok=True)
    for ext in ("pdf","png"):
        fig.savefig(folder/f"development-menu.{ext}",dpi=220,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":main()
