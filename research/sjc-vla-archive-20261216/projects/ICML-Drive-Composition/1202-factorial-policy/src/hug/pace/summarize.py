"""Compare normalized pace with native heads and whole clock transfer on the same 81 reconstructions."""
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from executed import ROOT,cache,metrics,estimator,read,save
from domains import source_map,summarize_subset,KEYS


def main():
    arms={}
    receipts={}
    for name in ("h81-a1","pace81-a1"):
        for row in cache(name):
            c=row["case"]
            arms[c["scenario_id"],c["seed"],c["arm"]]=row
        for r in read(ROOT/name/"acceptance.json")["receipts"]:
            c=r["case"]
            receipts[c["scenario_id"],c["seed"],c["arm"]]=r
    keys=sorted({k[:2] for k in arms})
    origins=source_map()["rows"]
    out={}
    for a,b in (("bba","bb"),("bba","ba"),("ba","bb"),("aab","aa"),("aab","ab"),("ab","aa")):
        rows=[]
        for key in keys:
            candidate=arms[key+(a,)]
            parent=arms[key+(b,)]
            c=candidate["case"]
            n=min(candidate["frames"],parent["frames"])
            x=metrics(candidate,candidate["frames"]); y=metrics(parent,parent["frames"])
            x.update(common_prefix_p95_abs_jerk_mps3=metrics(candidate,n)["p95_abs_jerk_mps3"],hdscore=receipts[key+(a,)]["score"]["hdscore"])
            y.update(common_prefix_p95_abs_jerk_mps3=metrics(parent,n)["p95_abs_jerk_mps3"],hdscore=receipts[key+(b,)]["score"]["hdscore"])
            rows.append(dict(case=c,source_group=origins[c["reconstruction"]]["source_group"],y=[x[k] for k in KEYS],b=[y[k] for k in KEYS]))
        ds=sorted({r["case"]["dataset"] for r in rows})
        subset=summarize_subset(rows)
        subset.update(arm=a,comparator=b)
        subset["official"]={m:estimator([q["case"] for q in rows],
            [receipts[k+(a,)]["score"][m] for k in keys],[receipts[k+(b,)]["score"][m] for k in keys])
            for m in ("hdscore","nc","rc","dac","ttc","pdms","c")}
        subset["by_domain"]={d:summarize_subset([q for q in rows if q["case"]["dataset"]==d]) for d in ds}
        subset["leave_one_domain_out"]={d:summarize_subset([q for q in rows if q["case"]["dataset"]!=d]) for d in ds}
        out[a+"_minus_"+b]=subset
    geometry={}
    for arm,native,donor in (("bba","rl","il"),("aab","il","rl")):
        gaps=[]; fallback=0; endpoint_errors=[]
        for k in keys:
            r=receipts[k+(arm,)]
            with (Path(r["episode"])/"factor-plans.jsonl").open() as trace:
                for line in trace:
                    v=json.loads(line)
                    g,t=[np.asarray(v[h],dtype=float)[4:40:5,:2] for h in (native,donor)]
                    executed=np.asarray(v["submitted"],dtype=float)
                    executed=np.column_stack((executed[:,1],-executed[:,0]))
                    length=lambda xy:float(np.linalg.norm(np.diff(xy,axis=0,prepend=np.zeros((1,2))),axis=1).sum())
                    fallback+=int(length(t)<=1e-10)
                    endpoint_errors.append(float(np.abs(executed[-1]-g[-1]).max()))
                    gaps.append(length(g)-length(executed))
        geometry[arm]=dict(decisions=len(gaps),donor_zero_budget=fallback,maximum_endpoint_error_m=max(endpoint_errors),
                           original_minus_transferred_chord_length_m=dict(mean=float(np.mean(gaps)),median=float(np.median(gaps)),
                           p95=float(np.quantile(gaps,.95)),max=float(np.max(gaps)),min=float(np.min(gaps))))
    result=dict(scenarios=len(keys),pairs=out,geometry=geometry,
                reference_fields="The bb/bb_mean fields in a pair denote its named comparator.",
                definition="Own source-path arclength budget and exact last pose; intermediate new knots may shorten discrete chords across bends. No terminal-path extrapolation.")
    save(ROOT/"pace81-a1"/"pace-transfer-summary.json",result)
    print(json.dumps({key:value["metrics"]["p95_abs_jerk_mps3"] for key,value in out.items()}))

if __name__=="__main__":
    main()
