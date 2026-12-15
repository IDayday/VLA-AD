"""Draw the two actual deployed policies' command traces for the median-separation witness."""
import os
import sys

from residual_panel import ROOT,read

os.environ["MPLCONFIGDIR"]=str(ROOT/"cache/matplotlib")
sys.path.append("/mnt/workspace/Alpamayo/public/envs/alpasim-common/lib/python3.12/site-packages")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tracking_geometry import load_vocabulary


def main():
    folder=ROOT/"evidence/resume-1204/reachable-starts"
    raw=read(folder/"real-requests/PASS.json")
    sample=next(r for r in raw["examples"] if r["panel"]=="TEST" and r["strength"]==.04)
    if not sample["raw_actions_differ"] or not sample["all_calls_match_original_export"]:
        raise ValueError("The selected example could not be verified through the deployed agent")
    histories=sorted(sample["histories"],key=lambda h:-len(h["tokens"]))
    palette=("#00695D","#B64C22")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
    fig,(left,right)=plt.subplots(1,2,figsize=(6.8,2.35),gridspec_kw={"width_ratios":[1.3,1],"wspace":.34})
    fig.subplots_adjust(left=.054,right=.975,bottom=.23,top=.83)
    left.axvspan(-1.5,.12,color="#dbe8e8",alpha=.9)
    left.set_title("A   Same last four observations",loc="left",fontsize=9.4)
    for h,y,col in zip(histories,(1.,0.),palette,strict=True):
        times=np.arange(1-len(h["tokens"]),1)*.5
        left.plot(times,np.full_like(times,y),color=col,marker="o",markersize=3,lw=1.7)
        left.plot(times[0],y,marker="D",color=col,markersize=5)
        left.annotate(f'Start at {times[0]:g} s',(times[0],y),xytext=(1,9),textcoords="offset points",fontsize=7,color=col)
    left.set_xlim(-8.7,.3);left.set_ylim(-.36,1.57);left.set_xticks([-8,-6,-4,-2,0])
    left.set_yticks([]);left.spines["left"].set_visible(False);left.set_xlabel("Time relative to current request (s)")
    left.grid(axis="x",color="#d8dcdf",linewidth=.5);left.set_axisbelow(True)
    right.set_title("B   Issued four-second trajectories",loc="left",fontsize=9.4)
    vocab=load_vocabulary();curves=[]
    for h,col,style in zip(histories,palette,("-","--"),strict=True):
        curve=np.vstack((np.zeros(2),vocab[h["actual_issued_ids"][-1],:,:2]))
        curves.append(curve)
        right.plot(curve[:,0],curve[:,1],style,color=col,lw=1.8,zorder=2)
        right.scatter(curve[::10,0],curve[::10,1],s=10,color=col,zorder=3)
    a,b=[c[-1] for c in curves]
    right.plot([a[0],b[0]],[a[1],b[1]],":",color="#35444a",lw=1)
    right.annotate(f'{sample["raw_max_distance_m"]:.2f} m',(a+b)/2,xytext=(-3,9),ha="center",textcoords="offset points",fontsize=7)
    right.grid(color="#d8dcdf",lw=.5);right.set_axisbelow(True);right.set_aspect("equal",adjustable="datalim")
    right.set_xlabel("Forward (m)");right.set_ylabel("Left (m)",labelpad=1);right.set_xlim(-.25,16.5)
    for ext in ("pdf","png"):
        fig.savefig(ROOT/"results/figures"/("reachable-start-plans."+ext),dpi=200)
    plt.close(fig)


if __name__=="__main__":main()
