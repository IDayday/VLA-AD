"""Contrast every accepted external action head with the same observed Waymo frames and strong controls."""
import json
from pathlib import Path
import sys
import numpy as np
T=Path(__file__).resolve().parents[2];sys.path.insert(0,str(T/"src/edge_waymo"))
from common import FREEZE, OUT, RUNTIME,sha,read,write
from score_validation import combine,paired_intervals
D=T/"results/evening-scorecard"
def main():
    base=OUT/"dlc/accepted.json";origin=read(base);freeze=read(FREEZE);labels=read(RUNTIME/"labels.json")
    if origin["freeze_sha256"]!=sha(FREEZE) or origin["row_scores"]["sha256"]!=sha(OUT/"dlc/row-scores.json"):
        raise ValueError("Original Waymo results changed")
    orig=read(OUT/"dlc/row-scores.json");arms=dict(orig["rfs"]);outcomes={k:v for k,v in origin["results"]["paired"]["arms"].items()}
    sources={k:str(base.relative_to(T)) for k in arms};roster=set(freeze["targets"])
    groups={}
    for key in sorted(roster):groups.setdefault(labels[key]["category"],[]).append(key)
    if len(roster)!=479 or any(set(x)!=roster for x in arms.values()):raise ValueError("Incomplete validation population")
    for where in (OUT/"extensions-dsw-cpu",OUT/"extensions"):
        for f in sorted(where.glob("heads/*/dlc/accepted.json")):
            r=read(f);arm=f.parents[1].name
            if r["status"]!="WOD_EXTENSION_PAIRED_ACCEPTED" or r["arm"]!=arm or r["base_acceptance"]["sha256"]!=sha(base):raise ValueError("Unbound Waymo baseline")
            raw=f.with_name("row-scores.json")
            if r["row_scores"]["sha256"]!=sha(raw):raise ValueError("Native extension data changed")
            values=read(raw)["rfs"]
            if set(values)!=roster or (arm in arms and arms[arm]!=values):raise ValueError("DLC and CPU verification differ")
            if abs(combine(values,groups)["rfs_overall"]-r["results"]["paired"]["rfs_overall"])>1e-10:raise ValueError("Category macro average differs")
            arms[arm]=values;outcomes[arm]=r["results"]["paired"];sources[arm]=str(f.relative_to(T))
    comparators=("native-soft-mix","original","teacher-native-soft-mix","expert","drivor-mean","compact-continuation","compact-nominee","tie-central","expert-original","recovery-held-target","kinematic-signed","kinematic-old-target","local-hard-behavior","local-drivor-mean","local-nominee")
    contrasts={}
    for a in arms:
        for b in comparators:
            if a==b or b not in arms:continue
            d=paired_intervals({"native-soft-mix":arms[a],"original":arms[b]},groups,True)["original"]
            contrasts[a+" minus "+b]=dict(diff=d["main_minus_comparator"],ci95=d["ci95"])
    scores={k:dict(rfs=v["rfs_overall"],ade4=v.get("common_4s",{}).get("ade_4s_m"),source=sources[k]) for k,v in outcomes.items()}
    write(D/"waymo.json",dict(frames=len(roster),sequences=len({t.rsplit("-",1)[0] for t in roster}),category_sizes={k:len(v) for k,v in groups.items()},
         source_freeze=sha(FREEZE),scores=scores,comparisons=contrasts))
    print({a:round(v["rfs"],4) for a,v in scores.items()},flush=True)
if __name__=="__main__":main()
