"""Compare registered residual policies to both deployed parents on the identical reconstruction panel."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("factorial_summary",HERE.parent/"summarize.py")
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


def table(root):
    acc=base.read(root/"acceptance.json")
    if not acc["complete"]:
        raise ValueError("Panel is incomplete")
    table={}
    for row in acc["receipts"]:
        c=row["case"]
        key=(c["reconstruction"],c["scenario_id"],c["seed"])
        cells=table.setdefault(key,{})
        if c["arm"] in cells:
            raise ValueError("Duplicate score")
        cells[c["arm"]]=row
    return table


def run(primary,projection):
    native,extra=table(primary),table(projection)
    if set(native)!=set(extra):
        raise ValueError("The two panels cover different cases")
    keys=sorted(native)
    clusters=[key[0] for key in keys]
    count=len(set(clusters))
    rng=np.random.default_rng(20261202)
    bootstrap=rng.integers(0,count,(5000,count))
    names=("aa","bb","low","high","rlsmooth","mid")
    cells=[{**native[key],**extra[key]} for key in keys]
    if any(not set(names)<=set(row) for row in cells):
        raise ValueError("Missing arm")
    metrics={}
    for m in base.METRICS:
        values={name:np.array([row[name]["score"][m] for row in cells]) for name in names}
        comparisons={k:values[k] for k in names}
        for a,b in [("low","aa"),("low","bb"),("low","mid"),("low","rlsmooth"),
                    ("high","aa"),("high","bb"),("high","low"),("rlsmooth","bb"),("mid","aa")]:
            comparisons[a+"_minus_"+b]=values[a]-values[b]
        comparisons["interaction"]=values["bb"]+values["aa"]-values["low"]-values["high"]
        metrics[m]={k:base.paired_estimator(v,clusters,bootstrap) for k,v in comparisons.items()}
    result=dict(scenarios=len(keys),reconstructions=count,episodes_per_arm=len(keys),seed=sorted({k[2] for k in keys}),
                method="five thousand paired reconstruction-cluster bootstrap resamples; equal weight per scenario",
                primary_metric="hdscore", metrics=metrics,
                all_first_input_equal=sum(len({x[n]["evidence"]["first_input_sha256"] for n in names})==1 for x in cells),
                all_first_noise_equal=sum(len({x[n]["evidence"]["first_noise_sha256"] for n in names})==1 for x in cells))
    base.save(projection/"projection-summary.json",result)
    print(json.dumps(dict(n=len(keys),hdscore=metrics["hdscore"]),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("primary")
    p.add_argument("projection")
    a=p.parse_args()
    root=HERE.parents[2]/"logs/hug"
    run(root/a.primary,root/a.projection)
