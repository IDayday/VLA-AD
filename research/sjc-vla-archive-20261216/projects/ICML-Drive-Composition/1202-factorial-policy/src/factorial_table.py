"""Publish all eight offline policies and paired factorial interactions in score points."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from analyze import summarize

ROOT=Path(__file__).resolve().parents[1]
df=pd.read_csv(ROOT/"delivery/replication/outcomes/qwen_factorial.csv.gz",dtype={"token":str})
names=np.array(["aa","aab","aba","ext_ab","ext_ba","bab","bba","bb"]).reshape(2,2,2)
results={}
for version in (1,2):
    cube=np.array([df[f"v{version}_{k}"].values for k in names.flat]).reshape(2,2,2,len(df))*100
    effects={k:cube[coord] for coord,k in np.ndenumerate(names)}
    for a,b,label in [(0,1,"path_distance"),(0,2,"path_pace"),(1,2,"distance_pace")]:
        effects[label]=np.diff(np.diff(cube,axis=a),axis=b).mean(axis=(0,1,2))
    effects["three_way"]=np.diff(np.diff(np.diff(cube,axis=0),axis=1),axis=2)[0,0,0]
    effects["distance_given_rl_path_and_supervised_pace"]=cube[1,1,0]-cube[1,0,0]
    effects["distance_given_rl_path_and_rl_pace"]=cube[1,1,1]-cube[1,0,1]
    effects["distance_pace_given_rl_path"]=effects["distance_given_rl_path_and_rl_pace"]-effects["distance_given_rl_path_and_supervised_pace"]
    results[version]=summarize(pd.DataFrame(effects),df.recording)
lengths=pd.read_csv(ROOT/"results/analysis-main/scene-metrics.csv.gz",usecols=["token","len_a","len_b"],dtype={"token":str}).set_index("token").loc[df.token]
within=(lengths.len_a<=lengths.len_b+1e-8)
timing=pd.read_csv(ROOT/"results/v2/dlc-qwen-test-20261122/aa.csv.gz",dtype={"token":str}).set_index("token")
ordered=timing.sort_values(["log_name","start_time"])
previous=within.reindex(ordered.index).groupby(ordered.log_name).shift(1)
missing=(ordered.two_frame_extended_comfort.notna() & previous.eq(False)).reindex(lengths.index)
subsets={}
for version,mask in [(1,within),(2,within & ~missing)]:
    sel=df.loc[mask.to_numpy()]
    ba,bab,bba,bb=[sel[f"v{version}_"+k].to_numpy()*100 for k in ("ext_ba","bab","bba","bb")]
    arr=pd.DataFrame({"supervised_pace_distance_effect":bba-ba,"reinforced_pace_distance_effect":bb-bab,"interaction":bb-bab-bba+ba})
    subsets[version]={"n":len(sel),"recordings":sel.recording.nunique(),"estimates":summarize(arr,sel.recording.to_numpy())}
out=ROOT/"results/analysis-main/offline-factorial-interactions.json"
out.write_text(json.dumps({"rows":len(df),"recordings":df.recording.nunique(),"score_points":results,"all_RL_path_cells_within_four_seconds":subsets},indent=2)+"\n")
def fmt(v):return f"{v['mean']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]"
tex=[r"\begin{table*}[t]\centering",
     r"\caption{The complete Qwen NAVTEST experiment at the primary action seed and five-second path convention. The upper block contains eight evaluated policies. The lower block contains recording-paired score interactions with 95\% intervals; the two-factor interactions average the difference of differences over the two levels of the remaining factor. A positive interaction means introducing the second reinforced component increases the benefit of introducing the first.}",
     r"\label{tab:full-factorial}",r"\small\begin{tabular}{llrr}\toprule",
     r"& & \multicolumn{2}{c}{Score (points)}\\",
     r"Path & Distance / pace donors & PDMS & ePDMS\\\midrule"]
for (g,l,t),key in np.ndenumerate(names):
    donors=["supervised","reinforced"]
    tex.append(f"{donors[g].capitalize()} & {donors[l]} / {donors[t]} & {results[1][key]['mean']:.2f} & {results[2][key]['mean']:.2f} "+r"\\")
tex.extend([r"\midrule",r"\multicolumn{2}{l}{Interaction} & PDMS change & ePDMS change\\"])
for key,label in [("path_distance",r"Path $\times$ distance"),("path_pace",r"Path $\times$ pace"),
                  ("distance_pace",r"Distance $\times$ pace"),("three_way",r"Path $\times$ distance $\times$ pace"),
                  ("distance_pace_given_rl_path",r"Distance $\times$ pace on the reinforced path")]:
    tex.append(r"\multicolumn{2}{l}{"+label+"} & "+fmt(results[1][key])+" & "+fmt(results[2][key])+r"\\")
tex.extend([r"\bottomrule\end{tabular}",r"\end{table*}"])
(ROOT/"paper/sections/factorial-interactions.tex").write_text("\n".join(tex)+"\n")
print(results[2]["distance_pace_given_rl_path"])
