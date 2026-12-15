"""Confirmatory paired actual jerk and registered secondary outcomes on 48 new configuration/seed pairs."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from executed import ROOT,cache,metrics,read,save
from domains import source_map,boot

RUN="confirm48-b1"
OUT=ROOT/RUN
FIELDS=("p95_abs_jerk_mps3","mean_speed_mps","collision_free","route_complete","route_completion","p95_abs_accel_mps2","duration_s","distance_m","braking_fraction","complete_without_collision")
OFFICIAL=("hdscore","pdms","nc","dac","ttc","rc","c")

def records(name):
    motion={(r["case"]["reconstruction"],r["case"]["arm"]):r for r in cache(name)}
    scores={(r["case"]["reconstruction"],r["case"]["arm"]):r for r in read(ROOT/name/"acceptance.json")["receipts"]}
    return motion,scores

def paired(rows,name,score,keys,a,b):
    full=[];prefix=[];graded=[]
    for rec in keys:
        first=rows[rec,a]; second=rows[rec,b]
        if first["case"]["scenario_id"]!=second["case"]["scenario_id"] or first["case"]["seed"]!=second["case"]["seed"]:
            raise ValueError(f"Unmatched arm conditions in {name}")
        n=min(first["frames"],second["frames"])
        full.append([metrics(row,row["frames"]) for row in (first,second)])
        prefix.append([metrics(row,n) for row in (first,second)])
        graded.append([score[rec,arm]["score"] for arm in (a,b)])
    return dict(full_episode=full,common_prefix=prefix,official=graded)

def estimate(y,d,source):
    valid=np.isfinite(y)
    data=np.array(y)[valid]
    domains=np.asarray(d)[valid];source=np.asarray(source)[valid]
    if not len(data):
        return {"n":0,"mean":None,"ci95":None,"source_group_ci":None}
    rng=np.random.default_rng(20261202)
    grouped=[np.flatnonzero(domains==k) for k in sorted(set(domains))]
    idx=np.column_stack([rng.choice(g,(10000,len(g)),replace=True) for g in grouped])
    bysource=boot(data[:,None],source)
    return dict(n=len(data),mean=float(np.mean(data)),ci95=np.quantile(data[idx].mean(axis=1),[.025,.975]).tolist(),
                source_group_ci=bysource[0].tolist() if bysource is not None else None)

def main():
    spec=read(OUT/"selection.json");old,oscores=records("h81-a1"); clocks,cscores=records("clock81-a1")
    old.update(clocks);oscores.update(cscores)
    current,nscores=records(RUN)
    keys=[r["reconstruction"] for r in spec["cases"]]
    domains=[r["dataset"] for r in spec["cases"]]
    origin=source_map()["rows"]
    sources=[origin[k]["source_group"] for k in keys]
    if len(keys)!=48 or len(set(keys))!=48 or sorted(Counter(domains).values())!=[12]*4 or len(current)!=144:
        raise ValueError("Confirmation roster does not match preregistration")
    for s in spec["cases"]:
        k=s["reconstruction"]
        for arm in ("ba","bb","anchored"):
            a=nscores[k,arm]["case"];b=oscores[k,arm]["case"]
            if a["scenario_id"]!=s["scenario_id"] or b["scenario_id"]!=s["original_scenario"] or a["seed"]!=20261202 or b["seed"]!=20261122 or a["yaml_sha256"]!=s["new_config_sha256"] or b["yaml_sha256"]!=s["original_config_sha256"] or a["yaml_sha256"]==b["yaml_sha256"]:
                raise ValueError("Wrong new/previous matched configuration")
    out={}
    portable=[]
    for a,b in (("ba","bb"),("anchored","bb"),("ba","anchored")):
        new=paired(current,"new",nscores,keys,a,b); prior=paired(old,"previous",oscores,keys,a,b)
        for i,k in enumerate(keys):
            pair={}
            for label,values,receipts in (("new",new,nscores),("original",prior,oscores)):
                pair[label]=dict(scenario_id=receipts[k,a]["case"]["scenario_id"],seed=receipts[k,a]["case"]["seed"],
                        scenario_mode=receipts[k,a]["case"]["mode"],load_HD_map=receipts[k,a]["case"]["load_HD_map"],simulator_seed=receipts[k,a]["simulator_seed"],
                        frames=[receipts[k,z]["frames"] for z in (a,b)],
                        measurements={span:dict(arm=values[span][i][0],comparator=values[span][i][1]) for span in values})
            portable.append(dict(contrast=a+"_minus_"+b,arm=a,comparator=b,reconstruction=k,dataset=domains[i],
                        source_group=sources[i],controller=dict(name="heading-axis-corrected iLQR",wall_time_cap_seconds=.05),
                        new=pair["new"],original=pair["original"]))
        row={}
        for typ in ("full_episode","common_prefix","official"):
            stats={}
            for field in (OFFICIAL if typ=="official" else FIELDS):
                y=np.array([[d[0][field],d[1][field]] for d in new[typ]],dtype=float)
                p=np.array([[d[0][field],d[1][field]] for d in prior[typ]],dtype=float)
                delta=y[:,0]-y[:,1];old_delta=p[:,0]-p[:,1]
                one=estimate(delta,domains,sources)
                one.update(arm_mean=float(np.nanmean(y[:,0])),comparator_mean=float(np.nanmean(y[:,1])),
                    old_effect_on_same_reconstructions=estimate(old_delta,domains,sources),
                    new_minus_old_effect=estimate(delta-old_delta,domains,sources))
                stats[field]=one
            row[typ]=stats
        out[a+"_minus_"+b]=row
    hashes={}
    for field in ("first_input_sha256","first_noise_sha256","first_reasoning_sha256"):
        hashes[field]=sum(len({nscores[k,a]["evidence"][field] for a in ("ba","bb","anchored")})==1 for k in keys)
    primary=out["ba_minus_bb"]["full_episode"]["p95_abs_jerk_mps3"]
    variants=Counter(nscores[k,"bb"]["case"]["mode"].split("_")[0] for k in keys)
    map_changes=Counter(str(bool(oscores[k,"bb"]["case"]["load_HD_map"]))+"->"+str(bool(nscores[k,"bb"]["case"]["load_HD_map"])) for k in keys)
    result=dict(n=len(keys),episodes=len(current),domains=dict(Counter(domains)),seed=20261202,
        new_mode_counts=dict(variants),old_to_new_load_HD_map=dict(map_changes),
        changed_simulator_seed=sum(nscores[k,"bb"]["simulator_seed"]!=oscores[k,"bb"]["simulator_seed"] for k in keys),
        original_seed=20261122,distinct_documented_or_nominal_sources=len(set(sources)),
        all_three_first_hash_matches=hashes,primary=primary,confirmatory_upper_limit_below_zero=bool(primary["ci95"][1]<0),
        comparisons=out,specification="Predeclared full-episode P95 |longitudinal jerk| contrast BA minus BB. Scenario and seed both change within previously evaluated reconstructions. Balanced domain-stratified percentile bootstrap (10,000); supplemental 5,000 source-group resamples.",
        applicability="A changed native configuration and new action seed on 48 reused reconstructions. HUGSIM also derives its traffic seed from the scenario ID. These changes cannot be isolated, and no new capture-session generalization is implied.")
    table=OUT/"paired-confirmation-cases.jsonl"
    tmp=table.with_suffix(".tmp");tmp.write_text("".join(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n" for r in portable));tmp.replace(table)
    save(OUT/"confirmatory-summary.json",result)
    print(json.dumps({"n":len(keys),"primary":primary},ensure_ascii=False))
if __name__=="__main__":
    main()
