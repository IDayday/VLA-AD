"""Apply the registered four-cell contrast algebra to actual on-policy motion outcomes."""
from pathlib import Path
import argparse
import numpy as np

from domains import boot,source_map
from executed import cache,metrics,METRICS,ROOT,save

PANELS={"h81-a1":(("aa","ab","ba","bb"),("geometry_B_minus_A","whole_clock_B_minus_A")),
        "projection81-a1":(("aa","low","high","bb"),("complementary_residual","projected_residual"))}

def main(run):
    arms,parts=PANELS[run]
    loaded={a:{} for a in arms}
    for folder in (("h81-a1",) if run=="h81-a1" else ("h81-a1","projection81-a1")):
        for r in cache(folder):
            c=r["case"];a=c["arm"]
            if a in loaded:
                loaded[a][c["reconstruction"]]=r
    keys=sorted(loaded[arms[0]])
    if len(keys)!=81 or any(set(loaded[a])!=set(keys) for a in arms):
        raise ValueError("Incomplete rectangular cohort")
    source=source_map()["rows"]
    data={"full_episode":[],"four_arm_equal_elapsed":[]}
    for k in keys:
        rows=[loaded[a][k] for a in arms]
        if len({(r["case"]["scenario_id"],r["case"]["seed"]) for r in rows})!=1:
            raise ValueError("Cross-arm episode mismatch")
        n=min(r["frames"] for r in rows)
        data["full_episode"].append([metrics(r,r["frames"]) for r in rows])
        data["four_arm_equal_elapsed"].append([metrics(r,n) for r in rows])
    weights={parts[0]:[-.5,-.5,.5,.5],parts[1]:[-.5,.5,-.5,.5],"interaction":[1,-1,-1,1],"both_minus_neither":[-1,0,0,1]}
    out={}
    for span,cohort in data.items():
        out[span]={}
        for m in METRICS:
            vals=np.array([[r[m] for r in row] for row in cohort],dtype=float)
            good=np.all(np.isfinite(vals),axis=1)
            ids=np.array(keys)[good]
            values=vals[good]
            origins=[source[k]["source_group"] for k in ids]
            res={}
            for contrast,coef in weights.items():
                z=values@np.asarray(coef,dtype=float)
                ci=boot(z[:,None],ids)
                sc=boot(z[:,None],origins)
                res[contrast]=dict(n=len(z),mean=float(np.mean(z)),ci95=ci[0].tolist() if ci is not None else None,
                                   source_group_ci=sc[0].tolist() if sc is not None else None)
            if not np.allclose(res[parts[0]]["mean"]+res[parts[1]]["mean"],res["both_minus_neither"]["mean"]):
                raise ValueError("Decomposition failed")
            out[span][m]=res
    result=dict(arms=arms,contrast_vectors_in_arm_order=weights,physical_metrics=out,
                definition="Whole episodes and, separately, a common elapsed time equal to the shortest of all four arms. Marginals average over the other policy-component setting; the two sum to both minus neither. Percentile intervals describe paired sampling, not scheduling/systematic uncertainty.")
    save(ROOT/run/"executed-factorial.json",result)
    print(run,out["full_episode"]["p95_abs_jerk_mps3"])

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",choices=PANELS)
    main(p.parse_args().run)
