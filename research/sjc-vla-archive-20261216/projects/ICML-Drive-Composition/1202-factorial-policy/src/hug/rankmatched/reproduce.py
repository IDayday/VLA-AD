"""Reproduce the rank-matched HUGSIM four-cell action comparison with NumPy alone."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

ARMS=("ba","bba","bab","bb")
EFFECTS={
    "budget_A_minus_B_at_pace_A":(1,-1,0,0),
    "budget_A_minus_B_at_pace_B":(0,0,1,-1),
    "pace_A_minus_B_at_budget_A":(1,0,-1,0),
    "pace_A_minus_B_at_budget_B":(0,1,0,-1),
    "budget_pace_interaction":(1,-1,-1,1),
    "budget_main_A_minus_B":(.5,-.5,.5,-.5),
    "pace_main_A_minus_B":(.5,.5,-.5,-.5),
}
def uncertainty(values,domains,sources):
    values=np.asarray(values,dtype=float)
    valid=np.isfinite(values)
    v=values[valid]; d=np.asarray(domains)[valid]; s=np.asarray(sources)[valid]
    if len(v)==0:return dict(n=0,mean=None,ci95=None,source_group_ci=None)
    rng=np.random.default_rng(20261202)
    strata=[np.flatnonzero(d==x) for x in sorted(set(d))]
    index=np.column_stack([rng.choice(g,(10000,len(g)),replace=True) for g in strata])
    groups=defaultdict(list)
    for i,g in enumerate(s):groups[g].append(i)
    sizes=np.array([len(idx) for idx in groups.values()])
    totals=np.array([v[idx].sum() for idx in groups.values()])
    pick=np.random.default_rng(20261202).integers(0,len(sizes),(5000,len(sizes)))
    bysource=np.quantile(totals[pick].sum(1)/sizes[pick].sum(1),[.025,.975]).tolist() if len(sizes)>1 else None
    return dict(n=len(v),mean=float(v.mean()),ci95=np.quantile(v[index].mean(1),[.025,.975]).tolist(),source_group_ci=bysource)

def calculate(rows,span,metric):
    if len(rows)!=16 or len({r["reconstruction"] for r in rows})!=16:
        raise ValueError("Expected the frozen 16 reconstruction roster")
    values=np.asarray([[r["cells"][a]["measurements"][span][metric] for a in ARMS] for r in rows],dtype=float)
    domains=[r["dataset"] for r in rows];sources=[r["source_group"] for r in rows]
    effects={}
    for name,coeff in EFFECTS.items():
        use=np.flatnonzero(coeff)
        delta=values[:,use]@np.asarray(coeff)[use]
        effects[name]=uncertainty(delta,domains,sources)
    return dict(cells={a:float(np.nanmean(values[:,i])) for i,a in enumerate(ARMS)},contrasts=effects)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("table",type=Path);p.add_argument("--span",choices=("whole","four_way_common_prefix","official"),default="whole")
    p.add_argument("--metric",default="p95_abs_jerk_mps3");p.add_argument("--verify-summary",type=Path);args=p.parse_args()
    rows=[json.loads(line) for line in args.table.read_text().splitlines()]
    result=calculate(rows,args.span,args.metric)
    if args.verify_summary:
        q=json.loads(args.verify_summary.read_bytes())["estimates"][args.span][args.metric]
        for a in ARMS:np.testing.assert_allclose(result["cells"][a],q["cells"][a],rtol=0,atol=1e-12)
        for name,estimate in result["contrasts"].items():
            for key,val in estimate.items():np.testing.assert_allclose(val,q["contrasts"][name][key],rtol=0,atol=1e-12)
    print(json.dumps(result,indent=2))

if __name__=="__main__":main()
