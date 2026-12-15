"""Paired HUGSIM outcomes for frozen-clock policies, their parents and timing controls."""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("projection_summary",HERE.parent/"projection/summarize.py")
shared=importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)

def main(primary,clock,projection=None):
    tables=[shared.table(p) for p in [primary,clock]+([projection] if projection else [])]
    keys=sorted(tables[0])
    if any(set(t)!=set(keys) for t in tables):
        raise ValueError("Differing cases between panels")
    arms=["aa","bb","anchored","free_clock","retime"]+(["low","rlsmooth","mid"] if projection else [])
    rows=[]
    for key in keys:
        combined={}
        for t in tables:
            combined.update(t[key])
        rows.append([combined[arm] for arm in arms])
    clusters=[k[0] for k in keys]
    n=len(set(clusters))
    rng=np.random.default_rng(20261202)
    boot=rng.integers(0,n,(5000,n))
    scores={}
    for metric in shared.base.METRICS:
        values=np.array([[r["score"][metric] for r in row] for row in rows])
        by_arm=dict(zip(arms,values.T))
        estimates=dict(by_arm)
        for comparator in arms:
            if comparator!="anchored":
                estimates["anchored_minus_"+comparator]=by_arm["anchored"]-by_arm[comparator]
        scores[metric]={k:shared.base.paired_estimator(v,clusters,boot) for k,v in estimates.items()}
    result=dict(scenarios=len(keys),reconstructions=n,metric=scores,primary_metric="hdscore",
                estimator="5000 paired reconstruction-cluster percentile bootstrap samples",
                paired_all_first_input_equal=sum(len({r["evidence"]["first_input_sha256"] for r in row})==1 for row in rows),
                paired_all_first_noise_equal=sum(len({r["evidence"]["first_noise_sha256"] for r in row})==1 for row in rows))
    shared.base.save(clock/"clock-summary.json",result)
    print(json.dumps(scores["hdscore"],indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("primary")
    p.add_argument("clock")
    p.add_argument("--projection")
    a=p.parse_args()
    root=HERE.parents[2]/"logs/hug"
    main(root/a.primary,root/a.clock,(root/a.projection if a.projection else None))
