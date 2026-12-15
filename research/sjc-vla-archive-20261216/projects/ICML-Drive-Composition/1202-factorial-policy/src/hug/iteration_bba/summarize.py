"""Matched exploratory BBA control under capped and uncapped iLQR on the same 16 configurations."""
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from confirmation.summarize import FIELDS,OFFICIAL,estimate,paired,records
from domains import source_map
from executed import ROOT,read,save

RUN="uncapped-bba16-a1"
OUT=ROOT/RUN

def collect(components):
    states={}
    scores={}
    for run,arm in components:
        rows,raw=records(run)
        states.update({k:v for k,v in rows.items() if k[1]==arm})
        scores.update({k:v for k,v in raw.items() if k[1]==arm})
    return states,scores

def main():
    original,original_scores=collect((("h81-a1","bb"),("h81-a1","ba"),("pace81-a1","bba")))
    uncapped,uncapped_scores=collect((("uncapped16-a1","bb"),("uncapped-ba16-a1","ba"),(RUN,"bba")))
    keys=sorted(k for k,a in uncapped_scores if a=="bba")
    origins=source_map()["rows"]
    datasets=[uncapped_scores[k,"bba"]["case"]["dataset"] for k in keys]
    groups=[origins[k]["source_group"] for k in keys]
    if len(keys)!=16 or any(datasets.count(d)!=4 for d in set(datasets)) or len(set(datasets))!=4:
        raise ValueError("Wrong sixteen reconstructed scenes")
    for k in keys:
        signatures={(s[k,a]["case"]["scenario_id"],s[k,a]["case"]["seed"],s[k,a]["simulator_seed"],s[k,a]["case"]["yaml_sha256"])
                    for s in (original_scores,uncapped_scores) for a in ("bba","ba","bb")}
        if len(signatures)!=1:
            raise ValueError("Scenario, action/traffic seed or config file differs")
    reference_solver=read(ROOT/"uncapped16-a1/rank-00/solver-settings.json")
    for run in ("uncapped16-a1","uncapped-ba16-a1",RUN):
        solvers=sorted((ROOT/run).glob("rank-*/solver-settings.json"))
        if len(solvers)!=16 or any(read(path)!=reference_solver for path in solvers):
            raise ValueError(f"Solver setting differs in {run}")
    case_table=[]
    comparisons={}
    for comparator in ("bb","ba"):
        contrast="bba_minus_"+comparator
        values={"new":paired(uncapped,"uncapped",uncapped_scores,keys,"bba",comparator),
                "original":paired(original,"capped",original_scores,keys,"bba",comparator)}
        for i,k in enumerate(keys):
            rec=dict(contrast=contrast,arm="bba",comparator=comparator,reconstruction=k,dataset=datasets[i],source_group=groups[i])
            for label,receipts in (("new",uncapped_scores),("original",original_scores)):
                r=receipts[k,"bba"]
                rec[label]=dict(scenario_id=r["case"]["scenario_id"],seed=r["case"]["seed"],simulator_seed=r["simulator_seed"],
                     wall_time_cap_seconds=None if label=="new" else .05,frames=[r["frames"],receipts[k,comparator]["frames"]],
                     measurements={span:dict(arm=pair[i][0],comparator=pair[i][1]) for span,pair in values[label].items()})
            case_table.append(rec)
        spans={}
        for span in values["new"]:
            spans[span]={}
            for field in (OFFICIAL if span=="official" else FIELDS):
                raw={label:np.array([[row[0][field],row[1][field]] for row in p[span]],dtype=float) for label,p in values.items()}
                new=raw["new"][:,0]-raw["new"][:,1]
                old=raw["original"][:,0]-raw["original"][:,1]
                stats=estimate(new,datasets,groups)
                stats.update(arm_mean=float(np.nanmean(raw["new"][:,0])),comparator_mean=float(np.nanmean(raw["new"][:,1])),
                    old_effect_on_same_reconstructions=estimate(old,datasets,groups),new_minus_old_effect=estimate(new-old,datasets,groups))
                spans[span][field]=stats
        comparisons[contrast]=spans
    dst=OUT/"paired-stopping-pace-cases.jsonl"
    tmp=dst.with_suffix(".tmp");tmp.write_text("".join(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n" for r in case_table));tmp.replace(dst)
    calc=dict(n=16,addition=16,contrasts=["bba_minus_bb","bba_minus_ba"],comparisons=comparisons,
              definitions={"new":"without the 50ms wall limit","original":"original 50ms stopping condition","new_minus_old_effect":"uncapped contrast minus capped contrast"},
              registration=read(OUT/"freeze.json"),settings_identical_on_all_48_subpanel_ranks=True,
              scope="Exploratory follow-up selected after the official pace effects were known. All configurations and action and traffic seeds are held fixed. BBA is allocated to its earlier uncapped BA rank for each reconstruction; actual device identity is checked separately.")
    save(OUT/"pace-stopping-rule-effects.json",calc)
    print(json.dumps({c:q["full_episode"]["p95_abs_jerk_mps3"] for c,q in comparisons.items()}))

if __name__=="__main__":
    main()
