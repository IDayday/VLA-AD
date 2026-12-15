"""Render tables from accepted cohort receipts without mixing intervention keys across families."""
from pathlib import Path
import json
root=Path(__file__).resolve().parents[1]
paper=root/"paper/sections"
res=root/"results"
def scalar(folder,kind):
    p=folder/"acceptance.json"
    if not p.exists():return {}
    j=json.loads(p.read_text())
    if j["status"]!="accepted":raise ValueError(p)
    if kind=="paired_session_bootstrap_0_1":
        return {k:100*v["mean"] for k,v in j[kind].items()}
    return {k:v["value"] for k,v in j[kind].items()}
def block(arm):
    return [scalar(res/f"projection/{arm}-v{v}-{s}","arm_metrics") for v,s in [(1,"test"),(2,"test"),(2,"navhard")]]
data={"proj":block("projection"),"clock":block("clock")}
data["cal"]=[scalar(res/f"calibration/calibration-v{v}-{s}","arm_metrics") for v,s in [(1,"test"),(2,"test"),(2,"navhard")]]
data["temp"]=[scalar(res/f"temporal/temporal-v{v}-test","paired_session_bootstrap_0_1") for v in [1,2]]+[{}]
base=json.loads((res/"analysis-main/summary.json").read_text())["full"]
data["fact"]=[{k.removeprefix("score."):v["mean"]*100 for k,v in base.items() if k.startswith("score.")},
    scalar(res/"v2/dlc-qwen-test-20261122","cells")|scalar(res/"v2/dlc-qwen-pace-20261122","cells"),
    scalar(res/"v2/dlc-qwen-navhard-20261122","cells")]
rows=[
 ("Supervised","clock","aa"),("Reinforced","clock","bb"),
 ("RL path, SFT clock (5 s)","fact","ext_ba"),("RL path/range, SFT pace","fact","bba"),
 ("Local position average","clock","posavg"),("Local speed retiming","clock","retime"),
 ("Historical pose ensemble","temp","temporal"),("Historical clock ensemble","temp","temporal_clock"),
 ("Projected update","proj","low"),("Remaining update","proj","high"),("Endpoint update","proj","endpoint"),("Midpoint","proj","mid"),
 ("Supervised pose cubic","proj","il_low"),("Reinforced pose cubic","proj","rlsmooth"),("Free pose cubic","proj","free_rl"),
 ("Uniform clock","clock","uniform"),("Quadratic clock","clock","constant_accel"),("Free cubic clock","clock","free_clock"),
 ("Measured-speed cubic clock","clock","anchored"),("Calibrated clock","cal","low"),("Unpaired calibration","cal","unpaired"),
 ("Speed-independent calibration","cal","constant"),("Reversed correction","cal","reverse")]
def table(choices,compact=False):
    txt=["\\begin{tabular}{lrrr}\\toprule","Policy & PDMS & ePDMS & NAVHARD \\\\ \\midrule"]
    for label,kind,k in choices:
        vals=[f"{cell[k]:.2f}" if k in cell else "--" for cell in data[kind]]
        if label=="Measured-speed cubic clock":label=r"\textbf{Measured-speed cubic clock}"
        txt.append(" & ".join([label,*vals])+r" \\")
    txt+=["\\bottomrule\\end{tabular}"]
    return "\n".join(txt)
(paper/"all-controls-table.tex").write_text(table(rows))
sel=[r for r in rows if r[0] in ("Supervised","Reinforced","Local speed retiming","Historical clock ensemble","Free cubic clock","Measured-speed cubic clock","Calibrated clock")]
(paper/"main-controls-table.tex").write_text(table(sel))
