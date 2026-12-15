"""Render outcome-label coverage and true-query comparisons from experiment receipts."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager,pyplot as plt
import numpy as np

TASK=Path(__file__).resolve().parents[1]
OUT=TASK.parent/"doc/work-output/1130-idea-pilot/assets"
FONT="/mnt/workspace/latex-tools/texlive/2026/texmf-dist/fonts/opentype/public/fandol/FandolHei-Regular.otf"
font_manager.fontManager.addfont(FONT)
plt.rcParams.update({"font.family":["FandolHei","DejaVu Sans"],"font.size":12,"axes.unicode_minus":False,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#8dafa4",
                     "axes.labelcolor":"#274643","figure.facecolor":"#fffefa","axes.facecolor":"#fffefa",
                     "savefig.facecolor":"#fffefa","xtick.color":"#314b49","ytick.color":"#314b49"})
TEAL="#076754";BLUE="#5b7a93";PALE="#aabbae";AMBER="#c38350";DARK="#293f41"


def read(path):return json.loads((TASK/path).read_text())


def costs():
    doc=read("results/motion-label-transport/summary.json")["populations"]["all195"]["real_scoring_costs"]
    case_costs=read("results/delivery-audit/target-accounting.json")["initial195"]["per_case"]
    fig,axes=plt.subplots(1,2,figsize=(10.0,4.6))
    for ax,key,title in zip(axes,("native_vla","all_targets"),("5 条 Qwen 及其重定时候选","26 条 Qwen 与控制候选")):
        d=doc[key];b=d["by_budget"]
        unique_counts={r[key]["direct_from_zero"] for r in case_costs}
        if len(unique_counts)!=1:raise ValueError("Use clustered resampling for a variable direct count")
        count=unique_counts.pop()
        values=[{"mean":count,"ci95":[count,count]},b["0"]["maximum_split"]["including_four_probe_calls_per_case"],
                b["4"]["random_order"]["including_four_probe_calls_per_case"],b["4"]["maximum_split"]["including_four_probe_calls_per_case"]]
        q=[v["mean"] for v in values]
        colors=[BLUE,PALE,AMBER,TEAL]
        y=np.arange(4)
        ax.barh(y,q,color=colors,height=.53)
        lim=max(q)*1.18
        for i,v in enumerate(values):
            lo,hi=v["ci95"];m=v["mean"]
            if hi-lo>1e-8:ax.errorbar(m,i,xerr=[[m-lo],[hi-m]],fmt="none",ecolor=DARK,capsize=3,lw=1)
            ax.text(hi+lim*.018,i,f"{m:.2f}",va="center",fontsize=11,color=DARK)
        ax.set_xlim(0,lim);ax.set_yticks(y,["去重逐条评分","四次探测后直接补查","探测＋随机询问＋补查","探测＋主动询问＋补查"])
        ax.invert_yaxis();ax.set_title(title,pad=12);ax.set_xlabel("封存反馈顺序回放，每状态开放次数");ax.grid(axis="x",alpha=.14);ax.set_axisbelow(True)
    fig.tight_layout(w_pad=2.3);fig.savefig(OUT/"teacher-query-cost.png",dpi=165,bbox_inches="tight");plt.close(fig)


def coverage():
    d=read("results/motion-label-transport/summary.json")["populations"]["all195"]["families"]
    keys=("native_il","native_rl","dense_controls");labels=("Qwen IL 原生及变速候选","Qwen RL 原生及变速候选","额外纵向控制候选")
    fig,ax=plt.subplots(figsize=(9,2.9));y=np.arange(len(keys))
    for i,k in enumerate(keys):
        r=d[k]["geometry_only"];n=r["targets"]
        values=np.array([r["certified_safe"],r["certified_contact"],r["abstain"]]);cur=0
        for j,(v,col,name) in enumerate(zip(values,(TEAL,AMBER,"#e5e9e4"),("可确定通过","可确定接触","需要补问"))):
            width=v/n*100;ax.barh(i,width,left=cur,height=.55,color=col,label=name if i==0 else None)
            if width>=7:ax.text(cur+width/2,i,f"{width:.0f}%",ha="center",va="center",fontsize=11,color="#fff" if j<2 else DARK)
            cur+=width
    ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xticks([0,25,50,75,100]);ax.set_xlabel("四次已知探测后，未查询目标的标签状态（%）")
    ax.legend(ncol=3,frameon=False,fontsize=10,loc="upper center",bbox_to_anchor=(.5,-.36))
    fig.tight_layout(rect=[0,.07,1,1]);fig.savefig(OUT/"teacher-coverage.png",dpi=165,bbox_inches="tight");plt.close(fig)


def case_panel():
    d=read("results/motion-label-transport/blind-path-fingerprints.json")
    with np.load(TASK/"results/motion-label-transport/blind-predictions.npz") as p:
        i=p["id"].tolist().index("m-36ad052f32ae-middle");matrix=p["prediction"][i,:,2:7]
    fig,ax=plt.subplots(figsize=(8.6,2.15))
    for w in range(2):
        for a in range(5):
            state=int(matrix[w,a]);color={-1:"#c7e1d4",1:"#f1d4bc",0:"#e6e9e4"}[state]
            ax.add_patch(plt.Rectangle((a-.5,w-.45),1,.9,fc=color,ec="#fffefa",lw=3))
            ax.text(a,w,{-1:"确定通过",1:"确定接触",0:"待核验"}[state],ha="center",va="center",color=DARK)
    ax.set_xlim(-.5,4.5);ax.set_ylim(1.55,-.55);ax.set_yticks([0,1],["慢车世界","快车世界"])
    ax.set_xticks(range(5),["IL 原计划","IL 温和减速","IL 较强减速","RL 原计划","RL 减速"])
    ax.tick_params(length=0);ax.spines["left"].set_visible(False);ax.spines["bottom"].set_visible(False)
    fig.tight_layout();fig.savefig(OUT/"teacher-waymo-candidates.png",dpi=160,bbox_inches="tight");plt.close(fig)


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True);costs();coverage();case_panel()
