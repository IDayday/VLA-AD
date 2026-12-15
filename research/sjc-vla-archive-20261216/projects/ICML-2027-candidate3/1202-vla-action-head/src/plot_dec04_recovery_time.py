"""Show the measured recovery-score curve and observed decision-ready times."""
import os
from pathlib import Path
import sys
import numpy as np
from residual_panel import ROOT,read

os.environ["MPLCONFIGDIR"]=str(ROOT/"cache/matplotlib")
sys.path.append("/mnt/workspace/Alpamayo/public/envs/alpasim-common/lib/python3.12/site-packages")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

E=ROOT/"evidence/resume-1204"


def main():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
    fig,(left,right)=plt.subplots(1,2,figsize=(9.5,3.6),gridspec_kw={"wspace":.43,"width_ratios":[1,1.1]})
    fig.subplots_adjust(left=.082,right=.98,bottom=.21,top=.82)
    rates=np.array([0,5,20,50,100])
    colors=["#046859","#a74d28"]
    for (scope,name),color in zip([("TUNE-confirmation","Confirmation"),("TEST","NAVTEST")],colors,strict=True):
        d=read(E/"interrupted-memory"/scope/"opened.json")
        data=[d["pairwise"][f"b01-p{x:02d}"]["score"] for x in rates]
        y=100*np.array([r["difference"] for r in data]);intervals=100*np.array([r["ci95"] for r in data]).T
        left.fill_between(rates,*intervals,color=color,alpha=.12,linewidth=0);left.plot(rates,y,"o-",color=color,label=name,lw=1.7,ms=4)
    left.set(xlabel="Probability of losing the previous command (%)",ylabel="Four-frame minus base ePDMS (points)",xticks=[0,20,50,100])
    left.set_title("A   Recovery on fixed logs without a deadline",loc="left",fontsize=10)
    left.legend(frameon=False,loc="upper left",fontsize=8)
    left.grid(axis="y",alpha=.25,lw=.6);left.set_axisbelow(True)
    s=read(E/"interrupted-memory/deadline-dsw/timings.json")
    t=read(E/"single-pass-recovery/deadline-dsw/PASS.json")
    rows=[[r[field] for r in data if r["cohort"]=="uniform"] for data,field in
          [(s["rows"],"base_ms"),(t["records"],"student_ms"),(s["rows"],"reconstruction_ms")]]
    if any(len(v)!=48 for v in rows):raise ValueError("Incorrect timed cohort")
    for y,(x,c) in enumerate(zip(rows,["#606a71","#00756d","#b35932"],strict=True)):
        vals=np.sort(np.asarray(x));offset=np.random.default_rng(923+y).uniform(-.12,.12,len(vals))
        right.scatter(vals,y+offset,color=c,s=7,alpha=.35,linewidth=0)
        med=np.median(vals);right.plot([med,med],[y-.17,y+.17],lw=2,color=c)
        right.text(med,y+.22,f"{med:.0f} ms",ha="center",va="bottom",fontsize=8,color=c)
    right.axvline(500,color="#474e55",ls="--",lw=1.1);right.text(508,2.55,"500 ms",fontsize=8,color="#474e55")
    right.set(yticks=[0,1,2],yticklabels=["Visual base","Single pass","Four frames"],ylim=(-.4,2.82),xlim=(320,1080),xlabel="Time after decoded request is presented (ms)")
    right.set_title("B   When a recovery command is ready",loc="left",fontsize=10)
    right.tick_params(axis="y",length=0,pad=2);right.spines["left"].set_visible(False);right.grid(axis="x",alpha=.2,lw=.6)
    for fmt in ("png","pdf"):fig.savefig(ROOT/"results/figures"/("recovery-score-and-deadline."+fmt),dpi=185)
    plt.close(fig)


if __name__=="__main__":main()
