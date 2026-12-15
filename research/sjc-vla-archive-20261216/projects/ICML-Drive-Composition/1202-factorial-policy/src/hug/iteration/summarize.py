"""Compare the nonofficial stopping rule with official runs on the same 16 reconstructions."""
from collections import defaultdict
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]/"logs/hug"
spec=importlib.util.spec_from_file_location("trace_repro",HERE.parent/"reproducibility.py")
repro=importlib.util.module_from_spec(spec)
spec.loader.exec_module(repro)
ARMS=("aa","bb","anchored","phase_rl")
METRICS=("hdscore","pdms","nc","dac","ttc","c","rc")

def table(run):
    acc=repro.read(ROOT/run/"acceptance.json")
    if not acc["complete"]:
        raise ValueError("Missing full acceptance")
    return {(r["case"]["scenario_id"],r["case"]["seed"],r["case"]["arm"]):r for r in acc["receipts"]}

def summary():
    altered=table("uncapped16-a1")
    original={}
    for run in ("h81-a1","clock81-a1","calibrated81-a1"):
        original.update(table(run))
    repeat=table("replay16-a1")
    scene_ids=sorted({k[:2] for k in altered})
    if len(altered)!=64 or len(scene_ids)!=16:
        raise ValueError("Expected 16 matched four-arm scenarios")
    groups=defaultdict(list)
    first_inputs=0
    for i,(s,seed) in enumerate(scene_ids):
        x=altered[s,seed,"bb"]["case"]
        groups[x["dataset"]].append(i)
        for arm in ARMS:
            key=(s,seed,arm)
            for field in ("reconstruction","yaml_sha256","seed","scenario_id","controller","arm"):
                if altered[key]["case"][field]!=original[key]["case"][field]:
                    raise ValueError(f"Case identity mismatch in {field}")
            first_inputs+=int(altered[key]["evidence"]["first_input_sha256"]==original[key]["evidence"]["first_input_sha256"])
    if sorted(len(v) for v in groups.values())!=[4]*4:
        raise ValueError("Unexpected domain balance")
    rng=np.random.default_rng(20261202)
    indices=np.column_stack([rng.choice(g,(10000,len(g)),replace=True) for g in groups.values()])
    def est(y):
        return dict(mean=float(np.mean(y)),interval=np.quantile(y[indices].mean(axis=1),[.025,.975]).tolist())
    out={}
    for metric in METRICS:
        y={name:{arm:np.array([panel[s,seed,arm]["score"][metric] for s,seed in scene_ids]) for arm in ARMS}
           for name,panel in (("official",original),("iteration",altered))}
        changes={arm:est(y["iteration"][arm]-y["official"][arm]) for arm in ARMS}
        for method,baseline in (("bb","aa"),("anchored","bb"),("phase_rl","bb"),("phase_rl","anchored")):
            contrast=method+"_minus_"+baseline
            delta_o=y["official"][method]-y["official"][baseline]
            delta_i=y["iteration"][method]-y["iteration"][baseline]
            changes[contrast]=dict(official=est(delta_o),iteration=est(delta_i),difference_between_controllers=est(delta_i-delta_o))
        replica=np.array([repeat[s,seed,"bb"]["score"][metric] for s,seed in scene_ids])
        changes["iteration_bb_minus_official_bb_replica"]=est(y["iteration"]["bb"]-replica)
        out[metric]=changes
    result=dict(episodes=64,matched_reconstructions=16,domains={k:len(v) for k,v in groups.items()},
                control="Original stopping criterion and maximum iteration count with only the wall-time budget removed",
                estimator="Four reconstruction-cluster draws within each domain for 10,000 paired bootstrap replicates",
                matched_first_observations=first_inputs,metrics=out)
    repro.save(ROOT/"uncapped16-a1"/"stopping-rule-sensitivity.json",result)
    print(json.dumps(out["hdscore"],indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("dsw","formal"))
    mode=p.parse_args().action
    if mode=="dsw":
        repro.compare(ROOT/"dsw-uncapped-repeat1",ROOT/"dsw-uncapped-repeat2","same-density-determinism.json")
    else:
        summary()
