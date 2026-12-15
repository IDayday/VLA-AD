"""Join v2.2 evidence only after verifying shard receipts, coverage, IDs and labels."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import pandas as pd
import numpy as np

from source_data import ROOT, TASK, RECOG, read, write, digest
from v2_inputs import V, BOUND, INPUT

SCORES=V/"work/scores"
DATA=V/"data"
REC=V/"records"
POOL=TASK.parents[1]/"compute-pool/pools/main"
SOURCE=RECOG/"1102-navsim_v2_epdms_evaluation/vendor/navsim_v2/navsim"
METRICS=["nc2","dac2","ddc2","tlc","ttc2","ep2","lk","hc","score2"]
BLOCK=40


def provenance(group):
    receipts={}
    for i in range(3):
        name=f"{group}-{i}"
        submission=read(POOL/"tasks"/(name+".json"))
        result=read(POOL/"results"/(name+".json"))
        state=read(SCORES/f"progress-{i}.json")
        assert state["errors"]==0 and state["expected"]==state["completed"]
        assert result["status"]=="COMPLETE" and result["returncode"]==0
        assert state["node"]==result["node"] and state["code"]==digest(ROOT/"code/rescore.py")
        code=submission["code_files"]
        assert all(h==digest(ROOT/"code"/Path(k).name) for k,h in code.items())
        receipts[name]=dict(status=result["status"],node=result["node"],code=code,rows=state["completed"],
                            task_digest=result["task_digest"],seconds=state["seconds"])
    assert sum(r["rows"] for r in receipts.values())==147882
    return receipts


def validate(d):
    assert d.child.is_unique and "error" not in d and not d.isnull().any().any()
    assert np.isfinite(d.drop(columns="child").values).all()
    assert ((d[METRICS]>=0)&(d[METRICS]<=1)).all().all()
    assert d[["tlc","lk","hc","ttc2"]].isin([0,1]).all().all()
    assert d.lk.eq(d.lk_run.lt(20)).all() and d.hc.eq(d.hc_flags.eq(0)).all()
    assert d.tlc.eq(d.tl_hits.eq(0)).all() and d.tl_hits.le(d.tl_red).all()
    assert d.tl_route.le(d.tl_frames).all() and d.tl_unknown.le(d.tl_controlled).all()
    assert d.loc[d.tl_red>0,"tl_route"].gt(0).all()
    formula=d.nc2*d.dac2*d.ddc2*d.tlc*(5*d.ep2+5*d.ttc2+2*d.lk+2*d.hc)/14
    assert np.allclose(d.score2,formula,atol=1e-10,rtol=0)


def collect(partial=False):
    assert digest(INPUT)==read(BOUND)["sha"]
    items=read(INPUT)
    files=sorted(SCORES.glob("[0-9]*.json"))
    expected=[SCORES/f"{i:05d}.json" for i in range((len(items)+BLOCK-1)//BLOCK)]
    if not partial:
        assert files==expected
    records=[]
    with ThreadPoolExecutor(10) as pool:
        for path,rows in zip(files,pool.map(read,files),strict=True):
            j=int(path.stem)*BLOCK
            assert [r["child"] for r in rows]==[row[2] for row,sha in items[j:j+BLOCK]]
            errors=[r for r in rows if "error" in r]
            if errors:
                raise ValueError((path,errors[0]))
            records.extend(rows)
    d=pd.DataFrame(records)
    validate(d)
    return d


def pin_sources():
    sources=[TASK.parent/"1121-first-baselines/code/navsim_r2/score.py"]
    sources.extend(SOURCE/p for p in [
        "evaluate/pdm_score.py","planning/metric_caching/metric_cache_processor.py",
        "planning/simulation/planner/pdm_planner/scoring/pdm_scorer.py",
        "planning/simulation/planner/pdm_planner/scoring/pdm_comfort_metrics.py",
        "planning/script/config/pdm_scoring/scorer/pdm_scorer.yaml",
        "traffic_agents_policies/log_replay_traffic_agents.py"])
    return {str(p.relative_to(TASK.parents[1])):digest(p) for p in sources}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--group",default="edge1210-s6-v2score-v1")
    parser.add_argument("--partial",action="store_true")
    args=parser.parse_args()
    d=collect(args.partial)
    print(len(d),d[METRICS].mean(),flush=True)
    if args.partial:
        return
    receipts=provenance(args.group)
    assert len(d)==147882
    hashes=pin_sources()
    d.to_csv(DATA/"scores.csv.gz",index=False,compression=dict(method="gzip",compresslevel=2,mtime=0))
    write(REC/"scoring.json",dict(status="PASS",rows=len(d),inputs=read(BOUND),receipts=receipts,
        versions=hashes,scored_sha=digest(DATA/"scores.csv.gz"),history_frames=4,future_frames=8,
        synthetic=True,interval_s=.1,duration_s=4,traffic="LogReplayTrafficAgents",EC=None,
        notes="Four-second trajectory screening only. No overlapping independent prediction for EC.",
        hc_flag_order=["longitudinal_accel","lateral_accel","jerk","longitudinal_jerk","yaw_accel","yaw_rate"],
        failures={k:int(d[k].lt(1).sum()) for k in METRICS},mean=d[METRICS].mean().to_dict()))


if __name__=="__main__":
    main()
