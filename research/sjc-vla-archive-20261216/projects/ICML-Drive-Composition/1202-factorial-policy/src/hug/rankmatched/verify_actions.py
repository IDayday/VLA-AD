"""Cross-check the native actions and independent four-second cumulative-distance implementation."""
from pathlib import Path
import hashlib
import json
import os
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
DATA=ROOT/"logs/hug"
os.environ["HUG_FACTOR_FROZEN"]=str(DATA/"h81-a1/frozen-code")
sys.path.insert(0,str(HERE))
from project import submitted

def main():
    rows=json.loads((DATA/"uncapped16-a1/acceptance.json").read_bytes())["receipts"]
    maxerr=0.
    tail=flat=total=0
    for case in rows:
        if case["case"]["arm"]!="bb":continue
        for line in (Path(case["episode"])/"factor-plans.jsonl").open():
            r=json.loads(line);a,b=[np.asarray(x,dtype=float)[4:40:5,:2] for x in (r["il"],r["rl"])]
            bb=submitted(r["il"],r["rl"],None,"bb")
            np.testing.assert_array_equal(bb,r["submitted"])
            pts=np.vstack(([0.,0.],b))
            dif=np.diff(pts,axis=0)
            step=np.linalg.norm(dif,axis=1);s=np.r_[0.,np.cumsum(step)]
            reach=np.linalg.norm(np.diff(np.vstack(([0.,0.],a)),axis=0),axis=1).sum()
            timing=s[1:]/s[-1] if s[-1]>1e-10 else np.arange(1,9)/8
            requests=reach*timing
            keep=np.r_[True,step>1e-10];positions=pts[keep];knots=s[keep]
            tangent=dif[np.flatnonzero(keep)[-1]-1]/step[np.flatnonzero(keep)[-1]-1] if len(positions)>1 else np.array([1.,0.])
            expected=np.stack([np.interp(requests,knots,positions[:,j]) for j in range(2)],axis=-1)
            expected+=np.maximum(requests-knots[-1],0.)[:,None]*tangent
            expected=expected[:,[1,0]]*np.array([-1.,1.])
            observed=submitted(r["il"],r["rl"],None,"bab")
            maxerr=max(maxerr,float(np.max(np.abs(observed-expected))))
            np.testing.assert_allclose(observed,expected,atol=1e-10,rtol=1e-10)
            tail+=int(reach>s[-1]+1e-10);flat+=int(s[-1]<1e-10);total+=1
    report=dict(previous_native_decisions=total,native_bb_exact=total,bab_independent_piecewise_arc_with_tangent_verified=total,bab_tail_extension_decisions=tail,stationary_native=flat,max_absolute_xy_error_m=maxerr,source_operator_sha256=hashlib.sha256((DATA/"h81-a1/frozen-code/operators.py").read_bytes()).hexdigest())
    for name in ("rankmatched-bb16-v1","rankmatched-bab16-v1"):
        (DATA/name/"adapter-equivalence.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)
if __name__=="__main__":main()
