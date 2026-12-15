"""Draw the measured value of two history substitutions and the public replay audit."""
import os
from pathlib import Path
import sys

import numpy as np
from residual_panel import ROOT, read, sha
from pack_labels import atomic_json

os.environ.setdefault("MPLCONFIGDIR", str(ROOT/"cache/matplotlib"))
sys.path.append("/mnt/workspace/Alpamayo/public/envs/alpasim-common/lib/python3.12/site-packages")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def draw():
    paths = [ROOT/f"results/three-references-v1/{s}/summary.json" for s in ("TUNE-confirmation","TEST")]
    audit = ROOT/"evidence/resume-1204/native-audit/world4scorer-mechanism-verified.json"
    target = ROOT/"results/figures"
    target.mkdir(parents=True,exist_ok=True)
    output=target/"replanning-observations-and-commands.pdf"
    plt.rcParams.update({"font.size":9, "pdf.fonttype":42, "axes.spines.top":False,
                         "axes.spines.right":False, "axes.labelsize":9})
    fig, (effects, agreement)=plt.subplots(1,2,figsize=(7.3,2.53),layout="constrained",
                                         gridspec_kw={"width_ratios":[1.17,1]})
    colors=("#17665e","#99441a")
    contrasts=("exact-base__reconstructed-common","actual-recurrent__exact-base")
    legends=("Restore previous observation","Restore issued command")
    for i,path in enumerate(paths):
        record=read(path)
        assert record["status"]=="PASS" and record["beta"]==.01
        stats=record["results"]["v2.2"]["pairwise"]
        for j,key in enumerate(contrasts):
            z=stats[key]["score"]
            mean,low,high=100*np.array([z["difference"],*z["ci95"]])
            effects.errorbar(mean,1-i+.13-j*.26, xerr=[[mean-low],[high-mean]],
                             fmt=("o","s")[j],color=colors[j],capsize=2.8,ms=5.5,lw=1.4,
                             label=legends[j] if i==0 else None)
    effects.axvline(0,color="#555555",linestyle=":",lw=.9)
    effects.set(yticks=[1,0],yticklabels=["Confirmation","NAVTEST"],ylim=(-.47,1.5),
                xlim=(-.015,.345),xticks=[0,.1,.2,.3],xlabel="Paired change in single-stage ePDMS")
    effects.set_title("A   What does the missing history cost?",loc="left",fontsize=10)
    effects.legend(frameon=False,fontsize=8,loc="upper right",bbox_to_anchor=(1.02,1.02),handletextpad=.3,borderpad=0)
    s=read(audit)["counts"]["certified_chain"]
    assert s["rows"]==6700
    for j,(key,label) in enumerate([("suffix_base_matches_online_physical","One initialization matches"),
                                   ("suffix_initial_physical_synchronization","All initializations agree")]):
        rates=100*np.asarray(s[key])/s["rows"]
        agreement.plot([1,2,3],rates,marker=("o","s")[j],color=colors[j],lw=1.7,ms=5,label=label)
    agreement.set(xticks=[1,2,3],xlim=(.82,3.18),ylim=(0,106),yticks=[0,25,50,75,100],
                  xlabel="Visible planning transitions",ylabel="Matched windows (%)")
    agreement.set_title("B   When is the command determined?",loc="left",fontsize=10)
    agreement.legend(frameon=False,fontsize=7.7,loc="lower right",handletextpad=.4,borderpad=0)
    for ax in (effects,agreement):
        ax.grid(axis="x" if ax is effects else "y",color="#d9dddb",linewidth=.6,zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(length=3)
    fig.savefig(output,metadata={"Author":"Anonymous Authors","Creator":"Matplotlib","CreationDate":None,"ModDate":None})
    plt.close(fig)
    atomic_json(target/"replanning-observations-and-commands.json",{
        "status":"PASS","figure_sha256":sha(output),
        "sources":{str(p.relative_to(ROOT)):sha(p) for p in [*paths,audit]},
        "agreement_denominator":s["rows"],"interval_unit":"recording","unit":"score points and percent"})


if __name__=="__main__":
    draw()
