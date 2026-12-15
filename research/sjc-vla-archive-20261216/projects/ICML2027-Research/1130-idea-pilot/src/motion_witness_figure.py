"""Render the independently verified standard-car witness pair in metric coordinates."""
import json
from pathlib import Path
import numpy as np
from motion_teacher_figures import OUT,TASK,TEAL,AMBER,DARK,BLUE,plt
from matplotlib.patches import Polygon
from matplotlib.lines import Line2D


def rectangle(center,yaw,length,width):
    r=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
    corners=np.array([[-length/2,-width/2],[length/2,-width/2],[length/2,width/2],[-length/2,width/2]])
    return corners@r.T+center


def run():
    data=json.loads((TASK/"results/motion-symbolic/example-passenger.json").read_text());witnesses=data["paired"]
    p=np.array(data["target_path_xyyaw"]);t=np.arange(17)*.25
    i=next(w["frame_index"] for w in witnesses if w["target"]==1)
    widx=data["world"] if isinstance(data["world"],int) else (0 if data["world"]=="slow" else 1)
    vel=data["speeds_m_s"][widx]
    for row in witnesses:
        expected=row["g_L_W_m"][0]+vel*row["t_seconds"]
        if not np.isclose(expected,row["actor_center_xyyaw"][0],atol=1e-8):
            raise ValueError("Illustrated speed disagrees with the audited witness")
    fig=plt.figure(figsize=(10,7.1),layout="constrained")
    grid=fig.add_gridspec(3,1,height_ratios=(2.4,1.0,1.0))
    ax=fig.add_subplot(grid[0])
    for j,w in enumerate(witnesses):
        gap,L,W=w["g_L_W_m"];curve=w["target_trace_m"]
        ax.plot(t,curve,color=TEAL if j==0 else "#b3572b",marker="o",ms=3.7,lw=2,label=f"初始中心距 {gap:.2f} 米")
    ax.axhline(0,color=DARK,lw=1.3);ax.axvline(t[i],color=BLUE,lw=1.0,ls="--")
    ax.set(xlabel="距决策开始（秒）",ylabel="两车分离余量（米）",xlim=(-.05,4.05))
    ax.set_title("同一条 Qwen IL 减速轨迹的物理余量",loc="left",fontsize=15)
    ax.legend(frameon=False,loc="upper right");ax.grid(axis="y",alpha=.14)
    ego=rectangle(p[i,:2],p[i,2],3.,1.6)
    for j,w in enumerate(witnesses):
        ax=fig.add_subplot(grid[j+1]);gap,L,W=w["g_L_W_m"]
        vehicle=rectangle(np.array([gap+vel*t[i],0]),0,L,W)
        if w["frame_index"]==i and not np.allclose(vehicle,w["actor_corners_xy"],atol=1e-8):
            raise ValueError("Illustrated vehicle corners disagree with the replay")
        ax.axhline(0,color="#b8c3be",ls=(0,(4,4)),lw=.8,zorder=0)
        ax.add_patch(Polygon(ego,closed=True,fc=TEAL,ec=DARK,alpha=.82))
        ax.add_patch(Polygon(vehicle,closed=True,fc=AMBER,ec="#974f2b",alpha=.74))
        ax.set_aspect("equal",adjustable="box");ax.set_xlim(15.8,32.7);ax.set_ylim(-1.4,1.35)
        ax.set_yticks([]);ax.set_title(f"同一时刻 {t[i]:.2f} 秒，初始中心距 {gap:.2f} 米",fontsize=11,loc="left",pad=1)
        if j==1:ax.set_xlabel("沿车道的实际位置（米）")
        ax.spines["left"].set_visible(False)
        ax.text(p[i,0],p[i,1],"自车",color="white",ha="center",va="center",fontsize=10)
        ax.text(gap+vel*t[i],0,"前车",color="#4a2e20",ha="center",va="center",fontsize=10)
    fig.savefig(OUT/"opposite-witnesses.png",dpi=170,bbox_inches="tight");plt.close(fig)


if __name__=="__main__":run()
