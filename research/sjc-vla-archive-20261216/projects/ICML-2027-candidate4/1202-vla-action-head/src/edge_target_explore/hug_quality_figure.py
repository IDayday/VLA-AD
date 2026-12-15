"""Plot native paired HD differences and their exact component allocation."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np

TASK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TASK / 'runtime/figure-tools/site'))
os.environ.setdefault("MPLCONFIGDIR",str(TASK / "runtime/report-matplotlib"))
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle


def main():
    source = TASK / "runtime/edge-target-explore/hug-native-quality/paired.json"
    data = json.loads(source.read_bytes())
    if (data["controller"],data["native_episodes"],data["actual_frames"]) != ("corrected_heading_v1",1308,86720):
        raise ValueError("Unexpected closed-loop protocol or coverage")
    rows = [("full","All episodes"),("pandaset","PandaSet"),("waymo","Waymo"),
            ("kitti360","KITTI-360"),("nuscenes","nuScenes")]
    columns = [("HD","Total HD"),("route","Route"),("nc","NC"),("ttc","TTC"),("dac","DAC"),("c","Comfort")]
    panels = [("anchor-bc-mean-pure-control", "B minus its three imitation heads"),
              ("expert","B minus the native G2 expert")]
    cmap = LinearSegmentedColormap.from_list("paired",
                ["#882d3d","#e8b5b7","#faf9f6","#a6d5cc","#17635f"])
    norm = TwoSlopeNorm(vmin=-12,vcenter=0,vmax=12)
    plt.rcParams.update({"font.size":9,"svg.fonttype":"none","pdf.fonttype":42,"font.family":"DejaVu Sans"})
    figure, axes = plt.subplots(1,2,figsize=(10.6,4.22))
    figure.subplots_adjust(left=.145,right=.986,bottom=.203,top=.72,wspace=.13)
    for i, (ax, (key,title)) in enumerate(zip(axes,panels,strict=True)):
        values = np.asarray([[data["groups"][group]["B_minus"][key][metric]["delta"]*100
                        for metric,_ in columns] for group,_ in rows])
        if np.max(np.abs(values[:,0]-np.sum(values[:,1:],axis=1)))>1e-9:
            raise ValueError("Components fail to recover the total")
        ax.imshow(values, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
        ax.set_title(title,loc="left", pad=26,fontsize=11,fontweight="bold",color="#21373c")
        ax.set_xticks(range(len(columns)),[label for _,label in columns])
        ax.xaxis.tick_top()
        ax.tick_params(axis="both", length=0,pad=5)
        ax.set_yticks(range(len(rows)),[f"{label} · {data['groups'][group]['episodes']}"
                                      for group,label in rows] if i==0 else [""]*len(rows))
        for y,(group,_) in enumerate(rows):
            for x,(metric,_) in enumerate(columns):
                low,high=data["groups"][group]["B_minus"][key][metric]["reconstruction_ci95"]
                value=values[y,x]
                ax.text(x,y,f"{value:+.2f}".replace("-","−"),ha="center",va="center",
                        fontweight="bold" if low>0 or high<0 else "normal",
                        color="white" if abs(value)>8.3 else "#172931",fontsize=9)
        for edge in range(len(rows)+1):
            ax.axhline(edge-.5,color="white",linewidth=1.4)
        for edge in range(len(columns)+1):
            ax.axvline(edge-.5,color="white",linewidth=1.4)
        ax.axvline(.5,color="#536770",linewidth=1.3)
        ax.add_patch(Rectangle((-.5,-.5),len(columns),1,fill=False,edgecolor="#54656b",lw=.9))
        for spine in ax.spines.values():spine.set_visible(False)
    figure.text(.035,.94,"Where the selected policy gains and loses closed-loop score",fontsize=17,
                fontweight="bold",ha="left",va="center",color="#172b32")
    figure.text(.035,.86,"HUGSIM, heading-corrected controller · 436 paired episodes · 81 reconstructions",
                fontsize=10,ha="left",color="#4a5d63")
    figure.text(.035,.111,"Entries are HD points (100 × HD-score). The five contributions sum to Total HD before rounding.",
                fontsize=9,color="#394c50")
    figure.text(.035,.061,"Bold values have pointwise 95% reconstruction-bootstrap intervals that exclude zero. Row labels give episode counts.",
                fontsize=9,color="#394c50")
    out=TASK/"results/evening-scorecard/hug-quality-components"
    out.mkdir(exist_ok=True,parents=True)
    for suffix in ("pdf","svg"):
        figure.savefig(out/f"closed-loop-score-components.{suffix}",facecolor="white")
    preview=TASK/"runtime/edge-evening/hug-quality-preview.png"
    figure.savefig(preview,dpi=135,facecolor="white")
    plt.close(figure)
    shutil.copyfile(out/"closed-loop-score-components.svg",
                    TASK.parent/"doc/work-output/1202-vla-action-head/closed-loop-score-components.svg")
    (out/"source.json").write_text(json.dumps({"source":str(source.relative_to(TASK)),
                "source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),"units":"100 x HD-score",
                "controller":data["controller"],"episodes":436,"reconstructions":81},indent=2)+"\n")


if __name__=="__main__":
    main()
