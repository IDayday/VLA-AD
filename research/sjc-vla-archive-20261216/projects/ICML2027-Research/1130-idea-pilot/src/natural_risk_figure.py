"""Show the sole liability-changing original/retimed menu in the independent 64-scene panel."""
import numpy as np
from matplotlib.patches import Polygon
from PIL import Image

from motion_teacher_figures import OUT, TASK, plt, read
from feedback_data import save_json


def separation(poly, target):
    edges=np.concatenate([np.roll(p,-1,axis=0)-p for p in (poly,target)])
    normals=np.column_stack((-edges[:,1],edges[:,0]))
    normals/=np.linalg.norm(normals,axis=1,keepdims=True)
    a,b=poly@normals.T,target@normals.T
    return np.max(np.maximum(a.min(axis=0)-b.max(axis=0),b.min(axis=0)-a.max(axis=0)))


def run():
    board="results/natural-risk-panel-confirm64"
    src="results/natural-observed-prior"
    choices=read(board+"/scored-rows.json")["rows"]
    rows=[r for r in choices if r["official_no_fault_values"][0]==1 and min(r["official_no_fault_values"][:7])<1]
    assert len(rows)==1
    row=rows[0]
    token=row["token"]
    turn=next(j for j,v in enumerate(row["official_no_fault_values"][:7]) if v<1)
    assert turn==1
    truth=next(r for r in read(src+"/target-truth.json")["rows"] if r["token"]==token)
    tick=truth["first_contact_tick"][turn]
    raw=np.load(TASK/src/"oracle"/(token+".npz"))
    ego=raw["target_coords"][:2,:,:4]
    actor=raw["actor_coords"]
    present=raw["target_present"]
    origin=ego[0,0].mean(0)
    ego=ego-origin
    actor=actor-origin
    # Decreasing raw map coordinates can still mean forward from the driver's viewpoint.
    e=ego[0,-1].mean(0)
    e/=np.linalg.norm(e)
    rotation=np.stack([e,[-e[1],e[0]]],axis=1)
    ego=ego@rotation
    actor=actor@rotation
    gap=np.array([[separation(p,other) if ok else np.nan for p,other,ok in zip(path,actor,present)] for path in ego])
    assert np.all(gap[0,present]>0) and np.where(gap[turn]<=0)[0][0]==tick
    pic=read(board+"/perception/"+token+".json")["front_paths"][-1]
    fig=plt.figure(figsize=(11.1,7.2))
    grid=fig.add_gridspec(2,2,height_ratios=[1.24,1],wspace=.23,hspace=.55)
    ax=fig.add_subplot(grid[0,0])
    with Image.open(pic) as im:ax.imshow(im)
    ax.axis("off")
    ax.set_title("当前真实前视相机",loc="left",fontsize=13)
    ax=fig.add_subplot(grid[0,1])
    times=np.arange(41)*.1
    cols=("#086754","#b5542a")
    labels=("Qwen 原生首条","同路径温和减速")
    for line,col,label in zip(gap,cols,labels):
        ax.plot(times,line,label=label,color=col,lw=2.3)
    ax.axhline(0,color="#344c4c",lw=1)
    ax.axvline(tick*.1,color="#57736d",ls="--",lw=.9)
    ax.scatter([tick*.1],[gap[turn,tick]],color=cols[turn],zorder=5)
    ax.set(xlabel="决策后时间（秒）",ylabel="分离轴余量（米）",xlim=(0,4.02))
    ax.legend(frameon=False,loc="upper right",fontsize=9)
    ax.set_title("被选交通体与两条实际执行轨迹",loc="left",fontsize=13)
    ax.grid(axis="y",alpha=.18)
    lower=[fig.add_subplot(grid[1,i]) for i in range(2)]
    limits=np.concatenate((ego[0,tick],ego[1,tick],actor[tick]))
    xlo,ylo=limits.min(axis=0)-1.1
    xhi,yhi=limits.max(axis=0)+1.1
    for j,ax in enumerate(lower):
        for p,c,label in ((ego[j,tick],cols[j],"自车"),(actor[tick],"#7689a1","目标车")):
            ax.add_patch(Polygon(p,facecolor=c,edgecolor="#263e41",alpha=.75,lw=1.2))
            ax.text(*p.mean(axis=0),label,va="center",ha="center",color="white",fontsize=10)
        ax.set(aspect="equal",xlim=(xlo,xhi),ylim=(ylo,yhi),xlabel="沿原生计划行进方向（米）")
        ax.set_title(f'{tick/10:.1f} 秒，{labels[j]}'+("通过" if j==0 else "首次接触"),loc="left",fontsize=12)
        ax.grid(alpha=.12)
        if j==0:ax.set_ylabel("横向（米）")
    fig.subplots_adjust(left=.075,right=.98,top=.94,bottom=.10)
    fig.savefig(OUT/"natural-retimed-contact.png",dpi=150,bbox_inches="tight")
    plt.close(fig)
    save_json(TASK/"results/natural-sparse-student/illustration.json",
              {"token":token,"group":row["session"],"selection":"sole liability-changing menu among the first seven",
               "first_contact_s":tick/10,"gap_m_at_tick":gap[:,tick].tolist(),
               "official_pdms":row["official_pdms_0_100"][:2],"source_camera":pic})


if __name__=="__main__":
    run()
