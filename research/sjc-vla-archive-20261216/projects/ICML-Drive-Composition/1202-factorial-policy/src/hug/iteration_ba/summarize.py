"""Whole-clock BA against native BB with identical controller settings, under both stopping rules."""
from pathlib import Path
import json
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from domains import source_map
from executed import ROOT, METRICS, cache, metrics, read, save
from confirmation.summarize import estimate

RUN="uncapped-ba16-a1"
def series(run,arm):
    states={v["case"]["reconstruction"]:v for v in cache(run) if v["case"]["arm"]==arm}
    raw={v["case"]["reconstruction"]:v for v in read(ROOT/run/"acceptance.json")["receipts"] if v["case"]["arm"]==arm}
    return states,raw

def main():
    components={key:series(run,arm) for key,run,arm in (
        ("official_ba","h81-a1","ba"),("official_bb","h81-a1","bb"),
        ("uncapped_ba",RUN,"ba"),("uncapped_bb","uncapped16-a1","bb"))}
    keys=sorted(components["uncapped_ba"][0])
    if len(keys)!=16 or set(keys)!=set(components["uncapped_bb"][0]):raise ValueError("Expected identical balanced 16 reconstructions")
    domains=[components["uncapped_bb"][0][k]["case"]["dataset"] for k in keys]
    if sorted(domains.count(d) for d in set(domains))!=[4]*4:raise ValueError("Source mix differs from the registered null roster")
    group=source_map()["rows"]
    sources=[group[k]["source_group"] for k in keys]
    tables={mode:{key:[] for key in components} for mode in ("whole","within_controller_common_prefix","all_four_common_prefix","official_scores")}
    for k in keys:
        four={name:pair[0][k] for name,pair in components.items()}
        if len({(r["case"]["scenario_id"],r["case"]["seed"]) for r in four.values()})!=1:raise ValueError(k)
        for name,r in four.items():
            family=name.split("_")[0]
            limits=[r["frames"],min(four[family+"_ba"]["frames"],four[family+"_bb"]["frames"]),min(t["frames"] for t in four.values())]
            for mode,n in zip(("whole","within_controller_common_prefix","all_four_common_prefix"),limits):
                tables[mode][name].append(metrics(r,n))
            tables["official_scores"][name].append(components[name][1][k]["score"])
    results={}
    for span,values in tables.items():
        fields=("hdscore","pdms","nc","dac","ttc","c","rc") if span=="official_scores" else METRICS
        results[span]={}
        for f in fields:
            y={name:np.array([r[f] for r in records],dtype=float) for name,records in values.items()}
            delta0=y["official_ba"]-y["official_bb"]
            delta1=y["uncapped_ba"]-y["uncapped_bb"]
            results[span][f]=dict(official_ba_minus_bb=estimate(delta0,domains,sources),
                uncapped_ba_minus_bb=estimate(delta1,domains,sources),
                uncapped_minus_official_difference_in_differences=estimate(delta1-delta0,domains,sources),
                arm_means={k:float(np.nanmean(v)) for k,v in y.items()})
    original_stage=ROOT/"uncapped16-a1"
    own=[read(f) for f in sorted((ROOT/RUN).glob("rank-*/solver-settings.json"))]
    previous=[read(f) for f in sorted(original_stage.glob("rank-*/solver-settings.json"))]
    if len(own)!=16 or len(previous)!=16 or any(q!=previous[0] for q in own+previous):raise ValueError("Executed solver receipts changed")
    ref_eq=read(ROOT/RUN/"adapter-equivalence.json")
    result=dict(n=16,additional_ba=16,reused_uncapped_bb=16,reused_official_ba=16,reused_official_bb=16,
        contrasts=results,earlier_16_and_supplement_16_solver_settings_equal=True,code_equivalence=ref_eq,
        scope="Official score, project heading-axis-corrected tracking interface. Iteration-controlled subset removes the 50ms cap only, preserving the 100-iteration maximum and convergence tolerance. Paired source-domain stratified reconstruction bootstrap and supplemental source-group bootstrap. The BA and earlier uncapped BB were collected in separate wall-clock windows; solver time stopping cannot explain differences under the uncapped condition.")
    portable=[]
    for i,k in enumerate(keys):
        cells={}
        for name,(states,raw) in components.items():
            row=raw[k]
            cells[name]=dict(arm=row["case"]["arm"],frames=row["frames"],
                wall_time_cap_seconds=None if name.startswith("uncapped") else .05,
                measurements={span:values[name][i] for span,values in tables.items()})
        portable.append(dict(reconstruction=k,dataset=domains[i],source_group=sources[i],
            scenario_id=components["uncapped_bb"][1][k]["case"]["scenario_id"],seed=20261122,
            controller="heading-axis-corrected iLQR",cells=cells))
    table=ROOT/RUN/"stopping-rule-four-cells.jsonl"
    tmp=table.with_suffix(".tmp");tmp.write_text("".join(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n" for r in portable));tmp.replace(table)
    save(ROOT/RUN/"ba-stopping-rule-effects.json",result)
    print(json.dumps({k:results["whole"][k] for k in ("p95_abs_jerk_mps3","mean_speed_mps")}))
if __name__=="__main__":
    main()
