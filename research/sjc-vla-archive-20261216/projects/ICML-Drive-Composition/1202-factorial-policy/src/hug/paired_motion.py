"""Executed-distance, safety and comfort contrasts between registered methods on the same scenes."""
import argparse
from collections import defaultdict
from pathlib import Path

from domains import KEYS, source_map, summarize_subset
from executed import ROOT, METRICS, cache, estimator, metrics, read, save

PAIRS={
    "projection81-a1":(("low","rlsmooth"),("low","mid"),("low","aa"),("high","low")),
    "clock81-a1":(("anchored","free_clock"),("anchored","retime"),("anchored","bb"),("anchored","rlsmooth")),
    "calibrated81-a1":(("phase_rl","bb"),("phase_rl","anchored"),("phase_rl","free_clock"),("phase_rl","retime"),("phase_rl","rlsmooth"))
}
SOURCES={"aa":"h81-a1","bb":"h81-a1","low":"projection81-a1","high":"projection81-a1",
         "rlsmooth":"projection81-a1","mid":"projection81-a1","anchored":"clock81-a1","free_clock":"clock81-a1",
         "retime":"clock81-a1","phase_rl":"calibrated81-a1"}

def compare(run):
    pairs=PAIRS[run]
    names={x for pair in pairs for x in pair}
    rows=defaultdict(dict)
    hd={}
    for source in {SOURCES[n] for n in names}:
        for r in cache(source):
            c=r["case"];key=(c["scenario_id"],c["seed"])
            if c["arm"] in names:
                rows[c["arm"]][key]=r
        for r in read(ROOT/source/"acceptance.json")["receipts"]:
            c=r["case"];hd[c["arm"],c["scenario_id"],c["seed"]]=r["score"]["hdscore"]
    origins=source_map()["rows"]
    result={}
    for a,b in pairs:
        keys=sorted(rows[a])
        if keys!=sorted(rows[b]):
            raise ValueError("Unmatched parent/control cohort")
        full=[];prefix=[];cases=[]
        domain_rows=[]
        for key in keys:
            x,y=rows[a][key],rows[b][key]
            c=x["case"]
            if c["reconstruction"]!=y["case"]["reconstruction"]:
                raise ValueError("Reconstruction mismatch")
            n=min(x["frames"],y["frames"])
            whole=[metrics(r,r["frames"]) for r in (x,y)]
            common=[metrics(r,n) for r in (x,y)]
            for row,short,arm in zip(whole,common,(a,b)):
                row["hdscore"]=hd[(arm,*key)]
                row["common_prefix_p95_abs_jerk_mps3"]=short["p95_abs_jerk_mps3"]
            full.append(whole);prefix.append(common);cases.append(c)
            domain_rows.append(dict(case=c,source_group=origins[c["reconstruction"]]["source_group"],
                                    y=[whole[0][m] for m in KEYS],b=[whole[1][m] for m in KEYS]))
        def calculate(values):
            out={}
            for m in METRICS:
                valid=[i for i,(x,y) in enumerate(values) if x[m] is not None and y[m] is not None]
                out[m]=estimator([cases[i] for i in valid],[values[i][0][m] for i in valid],[values[i][1][m] for i in valid])
                if "bb_mean" in out[m]:
                    out[m]["comparator_mean"]=out[m].pop("bb_mean")
            return out
        ds=sorted({c["dataset"] for c in cases})
        result[a+"_minus_"+b]=dict(arm=a,comparator=b,full_episode=calculate(full),common_prefix=calculate(prefix),
            source_inference=summarize_subset(domain_rows),
            by_domain={d:summarize_subset([q for q in domain_rows if q["case"]["dataset"]==d]) for d in ds},
            leave_one_domain_out={d:summarize_subset([q for q in domain_rows if q["case"]["dataset"]!=d]) for d in ds})
    save(ROOT/run/"direct-executed-comparisons.json",dict(run=run,comparisons=result,source_table_fields="The bb field of source and domain subtables denotes the named comparator for that specific contrast."))
    print(run,list(result))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",choices=PAIRS)
    compare(p.parse_args().run)
