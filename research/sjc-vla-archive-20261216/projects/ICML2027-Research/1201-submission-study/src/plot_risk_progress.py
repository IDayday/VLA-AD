"""Show how a progress requirement changes the attainable decision risk on actual plans."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from study_common import TASK,load


def main():
    d=load(TASK/"results/cross-acquisition/progress-sensitivity.json")["floors"]
    cut=[0.,.6,.8,.9];x=np.asarray(cut)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(1,2,figsize=(6.85,2.35),sharex=True)
    fig.subplots_adjust(left=.077,right=.98,bottom=.32,top=.85,wspace=.35)
    methods=[("fastest","Fastest plan","#56586f","s","--"),("slowest","Slowest eligible","#aa642a","v",":"),
             ("dev_fixed","Development-fixed order","#3979a2","o","-."),("winner","Full-table optimum","#007b69","D","-")]
    for ax,stat,label,scale in zip(axes,("mean_failure_rate","mean_planned_forward_m"),
                                   ("Failed stress worlds (%)","Planned forward distance (m)"),(100,1)):
        for key,name,col,mark,style in methods:
            ys=np.asarray([d[str(c)][key][stat]["mean"]*scale for c in cut])
            ax.plot(x,ys,color=col,marker=mark,linestyle=style,lw=1.45,ms=3.8,label=name)
        ax.set_xticks(x,["0%","60%","80%","90%"])
        ax.set_xlabel("Minimum fraction of the fastest plan's progress")
        ax.set_ylabel(label)
        ax.grid(axis="y",color="#dee4e4",lw=.55);ax.set_axisbelow(True)
    axes[0].set_ylim(0,42);axes[0].set_yticks([0,10,20,30,40]);axes[1].set_ylim(15,30)
    axes[0].set_title("a   Stress-test risk",loc="left",fontsize=9,fontweight="bold",pad=7)
    axes[1].set_title("b   Motion retained",loc="left",fontsize=9,fontweight="bold",pad=7)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=4,frameon=False,fontsize=7.4,bbox_to_anchor=(.5,0),
               columnspacing=1.3,handlelength=1.85)
    for ext in ("pdf","png"):
        fig.savefig(TASK/f"paper/figures/risk-progress.{ext}",bbox_inches="tight",pad_inches=.06,dpi=200)
    plt.close(fig)


if __name__=="__main__":main()
