"""Paired actual-motion, collision and route metrics from HUGSIM's executed vehicle states."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import yaml

ROOT=Path(__file__).resolve().parents[2]/"logs/hug"
DT=.25
PERIOD_US=250000
METRICS=("collision_free","route_complete","complete_without_collision","route_completion","distance_m",
         "duration_s","mean_speed_mps","p95_abs_accel_mps2","p95_abs_jerk_mps3","braking_fraction")

def read(p):
    return json.loads(p.read_bytes())

def save(p,data):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,separators=(",",":"),allow_nan=False)+"\n")
    tmp.replace(p)

def cache(run):
    result=ROOT/run/"acceptance.json"
    target=ROOT/run/"executed-state-cache.json"
    if not result.exists():
        raise FileNotFoundError(f"Waiting for full acceptance of {run}")
    digest=hashlib.sha256(result.read_bytes()).hexdigest()
    if target.is_file():
        data=read(target)
        if data["acceptance_sha256"]==digest:
            return data["episodes"]
    acc=read(result)
    if not acc["complete"]:
        raise ValueError("Incomplete run")
    out=[]
    for row in acc["receipts"]:
        case=row["case"]
        path=Path(row["episode"])
        cfg=yaml.safe_load(Path(case["scenario"]).read_bytes())
        trace=[json.loads(l) for l in (path/"factor-plans.jsonl").read_text().splitlines()]
        with (path/"data.pkl").open("rb") as stream:
            frames=pickle.load(stream)[0]["frames"]
        n=len(frames)
        if not n or len(trace)!=n or n!=row["frames"]:
            raise ValueError(f"Wrong trace lengths at {path}")
        t=np.array([q["t_us"] for q in trace])
        actual=np.array([q["time_stamp"] for q in frames])
        np.testing.assert_array_equal(t,PERIOD_US*np.arange(n))
        np.testing.assert_allclose(actual,(t+PERIOD_US)/1e6,rtol=0,atol=1e-7)
        speed=np.array([q["ego_speed"] for q in trace],dtype=float)
        observed_acc=np.array([q["ego_accel"] for q in trace],dtype=float)
        np.testing.assert_allclose(np.diff(speed)/DT,observed_acc[1:],rtol=0,atol=1e-7)
        # HUGSIM ground-plane coordinates use (start_ab[1], -start_ab[0]) in the recorded ego_box.
        start=np.array([cfg["start_ab"][1],-cfg["start_ab"][0]],dtype=float)
        xy=np.vstack([start,[frame["ego_box"][:2] for frame in frames]])
        metres=np.linalg.norm(np.diff(xy,axis=0),axis=1)
        np.testing.assert_allclose(metres[:-1]/DT,np.abs(speed[1:]),rtol=1e-6,atol=1e-5)
        events=[bool(frame["collision"]) for frame in frames]
        progress=[float(frame["rc"]) for frame in frames]
        if events[-1]!=row["terminal"]["collision"] or abs(progress[-1]-row["terminal"]["route_completion"])>1e-8:
            raise ValueError(f"Mismatch with terminal HUGSIM state at {path}")
        out.append(dict(case={k:case[k] for k in ("reconstruction","dataset","scenario_id","arm","seed")}, speed=speed.tolist(),
                        distance=metres.tolist(), first_collision=events.index(True)+1 if any(events) else None,
                        progress=progress,frames=n,terminal=row["terminal"]))
    save(target,dict(acceptance_sha256=digest,episodes=out))
    return out

def metrics(row,frames):
    speed=np.asarray(row["speed"][:frames])
    accel=np.diff(speed)/DT
    jerk=np.diff(accel)/DT
    distance=float(np.sum(row["distance"][:frames]))
    rc=row["progress"][frames-1]
    collision=row["first_collision"] is not None and row["first_collision"]<=frames
    return dict(collision_free=float(not collision),route_complete=float(rc>=1.0),
                complete_without_collision=float(rc>=1.0 and not collision),route_completion=rc,distance_m=distance,
                duration_s=frames*DT,mean_speed_mps=distance/(frames*DT),
                p95_abs_accel_mps2=float(np.quantile(abs(accel),.95)) if len(accel) else None,
                p95_abs_jerk_mps3=float(np.quantile(abs(jerk),.95)) if len(jerk) else None,
                braking_fraction=float(np.mean(accel<=-2.0)) if len(accel) else None)

def estimator(cases,candidates,parents):
    if not len(cases):
        return dict(n=0)
    groups=defaultdict(list)
    for i,c in enumerate(cases):
        groups[c["reconstruction"]].append(i)
    den=np.array([len(v) for v in groups.values()])
    vals=np.column_stack((candidates,parents))
    sums=np.array([vals[ids].sum(axis=0) for ids in groups.values()])
    rng=np.random.default_rng(20261202)
    if len(cases) in (16,48) and len(groups)==len(cases) and sorted(Counter(c["dataset"] for c in cases).values())==[len(cases)//4]*4:
        strata=defaultdict(list)
        for j,ids in enumerate(groups.values()):
            strata[cases[ids[0]]["dataset"]].append(j)
        resample=np.column_stack([rng.choice(v,(5000,len(v))) for v in strata.values()])
    else:
        resample=rng.integers(0,len(groups),(5000,len(groups)))
    boot=sums[resample].sum(axis=1)/den[resample].sum(axis=1)[:,None]
    delta=np.asarray(candidates)-parents
    return dict(n=len(cases),clusters=len(groups),arm_mean=float(np.mean(candidates)),bb_mean=float(np.mean(parents)),
                paired_delta=float(delta.mean()),ci95=np.quantile(boot[:,0]-boot[:,1],[.025,.975]).tolist(),
                greater=int(np.sum(delta>0)),equal=int(np.sum(delta==0)),less=int(np.sum(delta<0)))

def native_reference(run):
    if run=="rankmatched-bab16-v1":
        return "rankmatched-bb16-v1"
    if run in ("uncapped-ba16-a1","uncapped-bba16-a1","rankmatched-bb16-v1"):
        return "uncapped16-a1"
    return run if run in ("uncapped16-a1","confirm48-b1") else "h81-a1"

def summarize(run):
    rows=cache(run)
    baseline_run=native_reference(run)
    controls=cache(baseline_run)
    own_scores={(r["case"]["scenario_id"],r["case"]["seed"],r["case"]["arm"]):r["score"] for r in read(ROOT/run/"acceptance.json")["receipts"]}
    baseline_scores={(r["case"]["scenario_id"],r["case"]["seed"]):r["score"] for r in read(ROOT/baseline_run/"acceptance.json")["receipts"] if r["case"]["arm"]=="bb"}
    baseline={(r["case"]["scenario_id"],r["case"]["seed"]):r for r in controls if r["case"]["arm"]=="bb"}
    by_arm=defaultdict(list)
    for r in rows:
        c=r["case"]
        b=baseline[c["scenario_id"],c["seed"]]
        if b["case"]["reconstruction"]!=c["reconstruction"]:
            raise ValueError("Source reconstructions differ")
        n=min(r["frames"],b["frames"])
        by_arm[c["arm"]].append((c,metrics(r,r["frames"]),metrics(b,b["frames"]),metrics(r,n),metrics(b,n)))
    summary={}
    lines=[]
    for arm,comparisons in by_arm.items():
        for case,whole,bb,short,bb_short in comparisons:
            key=case["scenario_id"],case["seed"]
            reference=dict(run=baseline_run,arm="bb",scenario_id=case["scenario_id"],reconstruction=case["reconstruction"],
                           dataset=case["dataset"],seed=case["seed"],controller="heading-axis-corrected iLQR",wall_time_cap_seconds=None if baseline_run in ("uncapped16-a1","rankmatched-bb16-v1") else .05)
            lines.append(json.dumps(dict(run=run,case=case,reference=reference,official_score=own_scores[(*key,case["arm"])],
                       official_reference_score=baseline_scores[key],whole=whole,bb=bb,common_prefix=short,bb_common_prefix=bb_short),separators=(",",":"),allow_nan=False))
        full={}
        prefix={}
        for metric in METRICS:
            for ia,ib,target in ((1,2,full),(3,4,prefix)):
                valid=[v for v in comparisons if v[ia][metric] is not None and v[ib][metric] is not None]
                target[metric]=estimator([v[0] for v in valid],[v[ia][metric] for v in valid],[v[ib][metric] for v in valid])
        summary[arm]=dict(full_episode=full,common_prefix=prefix,source_episodes=len(comparisons))
    spec=dict(primary_comparator="fresh matching raw RL BB with the same controller, scene and episode seed",
              intervals="5000 paired reconstruction-cluster percentile bootstrap samples; the balanced 16- and 48-reconstruction panels hold domain sizes fixed",
              aggregation="one metric per episode, then equal episode weight; actual simulated duration = frames x 0.25 s",
              common_prefix="both arms evaluated through identical elapsed time min(T_arm,T_bb); their own on-policy states can differ",
              collision="No background or foreground collision during the evaluated steps; actual simulator events",
              route="final observed route-completion ratio from simulator, completion = ratio >=1; raw terminal ratio can exceed 1",
              movement="total executed planar ego distance, including first step from documented spawn; mean speed = distance / duration",
              derivatives="first/second differences of logged predecision forward speed at 0.25 s. With T observations, T-1 acceleration and T-2 jerk samples. Initial unavailable derivatives and final post-termination speed are excluded.",
              braking_fraction="fraction of observed acceleration samples <= -2.0 m/s^2; raw fraction from 0 to 1")
    path=ROOT/run/"executed-motion-cases.jsonl"
    tmp=path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines)+"\n")
    tmp.replace(path)
    save(ROOT/run/"executed-motion.json",dict(run=run,specification=spec,arms=summary))
    print(json.dumps(dict(run=run,arms={k:v["source_episodes"] for k,v in summary.items()})))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("--cache-only",action="store_true")
    a=p.parse_args()
    if a.cache_only:
        print(len(cache(a.run)))
    else:
        summarize(a.run)
        from domains import results as domain_results
        domain_results(a.run)
        if a.run in ("projection81-a1","clock81-a1","calibrated81-a1"):
            from paired_motion import compare
            compare(a.run)
        if a.run in ("uncapped16-a1","pace81-a1","confirm48-b1","uncapped-ba16-a1","uncapped-bba16-a1","rankmatched-bb16-v1","rankmatched-bab16-v1"):
            import subprocess
            import sys
            extra={"rankmatched-bb16-v1":Path(__file__).with_name("rankmatched")/"native_repeat.py","rankmatched-bab16-v1":Path(__file__).with_name("rankmatched")/"summarize.py","uncapped16-a1":Path(__file__).with_name("iteration")/"executed_sensitivity.py",
                   "pace81-a1":Path(__file__).with_name("pace")/"summarize.py","confirm48-b1":Path(__file__).with_name("confirmation")/"summarize.py","uncapped-ba16-a1":Path(__file__).with_name("iteration_ba")/"summarize.py","uncapped-bba16-a1":Path(__file__).with_name("iteration_bba")/"summarize.py"}[a.run]
            subprocess.run([sys.executable,"-B",extra],check=True)
