"""Make standalone scientific figures directly from the audited grouped estimates."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager,pyplot as plt
import numpy as np

TASK=Path(__file__).resolve().parents[1]
ROOT=TASK/"results/motion-learning"
OUT=TASK.parent/"doc/work-output/1130-idea-pilot/assets"
FONT=Path("/mnt/workspace/latex-tools/texlive/2026/texmf-dist/fonts/opentype/public/fandol/FandolHei-Regular.otf")
font_manager.fontManager.addfont(str(FONT))
plt.rcParams.update({"font.family":["FandolHei","DejaVu Sans"],"font.size":11,"axes.unicode_minus":False,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.labelcolor":"#304946",
                     "axes.edgecolor":"#98aaa3","xtick.color":"#354e4b","ytick.color":"#354e4b",
                     "figure.facecolor":"#fffefa","axes.facecolor":"#fffefa","savefig.facecolor":"#fffefa"})
C=["#0c6958","#b45c28","#406d94","#6e7166","#a9863e"]


def source(path,pop="all_group_oof"):
    return json.loads((ROOT/path/"summary.json").read_text())[pop]


def forest():
    names=[("不读取历史的学习策略","lean_vla","trained_static"),
           ("原生 Qwen 轨迹投影到二选一","lean_vla","native_quantized"),
           ("轻量目标检测＋光流读出","lite","learned"),
           ("较大目标检测＋光流读出","tracker","learned"),
           ("Qwen 表征和轨迹训练的动作头","lean_vla","learned"),
           ("知道未来时的菜单上限","lean_vla","oracle")]
    fig,axes=plt.subplots(1,2,figsize=(11,3.8),sharey=True)
    for ax,profile,title in zip(axes,("constant","endpoints"),("匀速历史  ·  195 对","相同首末图像  ·  73 对")):
        for i,(label,chan,kind) in enumerate(names):
            row=source(f"experts-{chan}-{profile}")["methods"][kind]["minus_best_fixed_pp"]
            mu=row["mean"];lo,hi=row["ci95"];color=C[0] if kind in ("learned","oracle") and chan=="lean_vla" else C[2]
            ax.errorbar(mu,i,xerr=[[mu-lo],[hi-mu]],fmt="o",color=color,capsize=3,lw=1.8,ms=6)
        ax.axvline(0,color="#475653",ls="--",lw=1)
        ax.set_title(title,pad=11,fontsize=13);ax.grid(axis="x",alpha=.14);ax.set_xlabel("相对组内最佳共同动作的物理得分差（点）")
    axes[0].set_yticks(range(len(names)),[v[0] for v in names]);axes[0].invert_yaxis()
    fig.tight_layout(pad=1.1);fig.savefig(OUT/"history-value.png",dpi=170,bbox_inches="tight");plt.close(fig)


def budget():
    fig,axes=plt.subplots(1,2,figsize=(9.8,4.2),sharey=False)
    keys=(("moment_price","预测历史专属收益"),("direct_current","预测相对当前默认的增益"),
          ("action_conditional","按候选动作预测增益"),("static_uncertainty","单帧动作不确定性"))
    for ax,profile,title in zip(axes,("constant","endpoints"),("匀速历史  ·  195 对","相同首末图像  ·  73 对")):
        data=source(f"lean_vla-learned-{profile}")
        for i,(key,label) in enumerate(keys):
            xx=[];yy=[]
            for q,entry in data["budgets"].items():
                xx.append(entry["actual_fraction"]*100);yy.append(entry["designs"][key]["minus_random_pp"]["mean"])
            ax.plot(xx,yy,marker=["o","s","^","D"][i],label=label,color=C[i],lw=2 if i==0 else 1.4,
                    linestyle="solid" if i<2 else "dashed",ms=5)
        ax.axhline(0,color="#6c7b75",lw=1);ax.set_title(title);ax.set_xticks([25,50,75]);ax.set_xlabel("分配给时序专家的状态（%）");ax.grid(axis="y",alpha=.15)
    axes[0].set_ylabel("相对同预算随机调用（物理得分点）")
    lines,labels=axes[0].get_legend_handles_labels();fig.legend(lines,labels,loc="lower center",ncol=2,frameon=False,fontsize=9)
    fig.tight_layout(rect=[0,.17,1,1],pad=1);fig.savefig(OUT/"history-quota.png",dpi=170,bbox_inches="tight");plt.close(fig)


if __name__=="__main__":
    forest();budget()
