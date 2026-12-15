"""Plot paired native query counts and their relation to measured runtime."""
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from study_common import TASK, load


def smart_effect():
    folder = TASK / "results/smart/formal-density12-r3"
    units = load(folder / "ACCEPTED.json")
    by_log = defaultdict(lambda:np.zeros((2, 2)))
    for key in sorted(units["sources_sha256"]):
        row = load(folder / "rows" / (key + ".json"))
        data = row["horizons"]["4.0"]["strategies"]
        for i, method in enumerate(("token", "key")):
            for action in data[method].values():
                by_log[row["recording"]][i] += [action["fresh_network_calls"], action["outer_loop_s"]]
    if len(by_log) != 12 or units["draw_units"] != 24:
        raise ValueError("Incomplete SMART boards")
    a = np.stack(list(by_log.values()))
    replicates = np.random.default_rng(12012026).integers(0, len(a), (20000, len(a)))
    total = a.sum(0)
    resampled = a[replicates].sum(1)
    estimates = 1-total[0]/total[1]
    intervals = np.quantile(1-resampled[:,0]/resampled[:,1], [.025, .975], axis=0)
    return [dict(estimate=float(v), ci95=list(intervals[:,k])) for k,v in enumerate(estimates)]


def main():
    x = load(TASK / "results/primary-native-receipts.json")
    a = x["hug"]; b = x["nuplan"]
    corpus = [("kitti360","KITTI-360"),("nuscenes","nuScenes"),("pandaset","PandaSet"),("waymo","Waymo")]
    c_local, c_shared, c_wall = "#696b7a", "#007c78", "#cc6b26"
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":7.7, "pdf.fonttype":42,
                         "axes.spines.top":False, "axes.spines.right":False})
    fig,(paired,effect) = plt.subplots(1,2, figsize=(6.9, 2.38), gridspec_kw={"width_ratios":[1.03,1.15]})
    fig.subplots_adjust(left=.078, right=.98, top=.85, bottom=.22, wspace=.55)
    for i,(k,_) in enumerate(corpus):
        rows=[r["methods"] for r in a["cases"] if r["dataset"]==k]
        jitter=np.linspace(-.085,.085,len(rows))
        for j,r in enumerate(rows):
            xx=np.array([i-.18,i+.18])+jitter[j]
            yy=[r["local_optimal"]["calls"],r["gbs"]["calls"]]
            paired.plot(xx,yy,lw=.68,color="#abb9b8",alpha=.68,zorder=2)
            paired.scatter(xx,yy,s=8,c=[c_local,c_shared],edgecolors="none",zorder=3,alpha=.76)
        paired.scatter([i-.18,i+.18],[np.mean([r[m]["calls"] for r in rows]) for m in ("local_optimal","gbs")],
                       marker="D",c=[c_local,c_shared],s=27,edgecolors="white",linewidths=.5,zorder=4)
    paired.set_xticks(range(4),[v for _,v in corpus],fontsize=6.8)
    paired.set_ylabel("Native calls per reconstruction")
    paired.set_ylim(-1,51);paired.set_yticks([0,12,24,36,48])
    paired.grid(axis="y",color="#dde2e3",lw=.5);paired.set_axisbelow(True)
    paired.set_title("a   One line per reconstruction",loc="left",fontsize=8.5,fontweight="bold",pad=8)
    paired.legend(handles=[Line2D([],[],color=c_local,marker="o",lw=0,label="Within action"),
                           Line2D([],[],color=c_shared,marker="o",lw=0,label="Shared layout")],
                  ncol=2,frameon=False,loc="upper center",bbox_to_anchor=(.49,-.13),fontsize=6.7,
                  handlelength=.7,columnspacing=.9)
    comparisons = [(a["paired"]["calls"]["recording"],a["paired"]["with_teacher_s"]["recording"]),
                   (b["paired_by_city"]["calls"],b["paired_by_city"]["times"]), smart_effect()]
    effect.axvline(0,color="#777d80",lw=.75)
    for y,comparison in enumerate(comparisons):
        for off,r,color in zip((.14,-.14),comparison,(c_shared,c_wall)):
            v=100*r["estimate"];lo,hi=np.asarray(r["ci95"])*100
            effect.errorbar(v,2-y+off,xerr=np.array([[v-lo],[hi-v]]),color=color,fmt="o",
                            capsize=2,lw=1.15,ms=4.3,zorder=3)
    effect.set_yticks([2,1,0],["HUGSIM","nuPlan IDM","SMART, 4 s"])
    effect.set_ylim(-.5,2.6);effect.set_xlim(-8,42);effect.set_xticks([0,10,20,30,40])
    effect.set_xlabel("Reduction relative to the paired baseline (%)")
    effect.grid(axis="x",color="#dde2e3",lw=.5);effect.set_axisbelow(True)
    effect.set_title("b   Calls and elapsed time",loc="left",fontsize=8.5,fontweight="bold",pad=8)
    effect.legend(handles=[Line2D([],[],color=c_shared,marker="o",lw=1,label="Calls"),
                           Line2D([],[],color=c_wall,marker="o",lw=1,label="Time")],
                  ncol=2,frameon=False,loc="upper center",bbox_to_anchor=(.48,-.24),fontsize=6.7,
                  handlelength=1.15,columnspacing=1)
    stem=TASK/"paper/figures/confirmation-efficiency"
    for ext in ("pdf","png"):
        fig.savefig(stem.with_suffix("."+ext),bbox_inches="tight",pad_inches=.06,dpi=200)
    plt.close(fig)


if __name__=="__main__":
    main()
