"""Check true closed-loop parity and measured throughput under a shared accelerator."""
import argparse
from pathlib import Path
import json
import statistics

import numpy as np

ROOT=Path(__file__).resolve().parents[2]/"logs/hug"

def read(p):
    return json.loads(p.read_bytes())

def rows(run):
    r=read(run/"acceptance.json")["receipts"]
    return {(x["case"]["scenario_id"],x["case"]["seed"],x["case"]["arm"]):x for x in r}

def performance(run,receipts,telemetry):
    intervals=[]
    for v in receipts:
        end=(Path(v["episode"])/"COMPLETE.json").stat().st_mtime
        intervals.append((end-v["seconds"],end))
    first=min(t[0] for t in intervals)
    last=max(t[1] for t in intervals)
    spans=sorted({t for f in intervals for t in f})
    overlap_s=sum(b-a for a,b in zip(spans,spans[1:]) if sum(start<=a and b<=end for start,end in intervals)>=2)
    frames=sum(v["frames"] for v in receipts)
    launch=read(run/"completed-density.json")
    raw=[json.loads(l) for l in telemetry.read_text().splitlines()]
    active=[x for x in raw if any(l<=x["time"]<=h for l,h in intervals)]
    if not active:
        raise ValueError("No monitor samples during execution")
    g=[v for x in active for v in x["gpu"]]
    mem=[x["cgroup_bytes"] for x in raw]
    return dict(frames=frames,episodes=len(receipts),episode_span_s=last-first,active_span_fps=frames/(last-first),
                overlap_s=overlap_s,whole_job_s=launch["completed"]-launch["started"],
                mean_gpu_util_pct=statistics.mean(x["util_pct"] for x in g),observed_max_gpu_memory_mib=max(x["used_mib"] for x in g),
                observed_peak_cgroup_active_gib=max(x["usage"]-x["total_inactive_file"] for x in mem)/2**30,
                max_app_rss_gib=max(sum(p["rss_mib"] for p in x["scientific_processes"]) for x in raw)/1024,
                source="Includes render/scoring/episode resets in span; accelerator utilization polled each three seconds",
                sample_count=len(active),per_episode_s=[v["seconds"] for v in receipts])

def compare(single,double):
    left,right=rows(single),rows(double)
    if set(left)!=set(right):
        raise ValueError("The benchmark inputs differ")
    evidence=[]
    for key in sorted(left):
        a,b=left[key],right[key]
        def trace(r):
            return [json.loads(l) for l in (Path(r["episode"])/"factor-plans.jsonl").read_text().splitlines()]
        x,y=trace(a),trace(b)
        pairs=list(zip(x,y))
        evidence.append(dict(scene=key[0],arm=key[2],lengths=[len(x),len(y)],full_length_equal=len(x)==len(y),
                             per_step_input_equal=sum(l["input_sha256"]==r["input_sha256"] for l,r in pairs),
                             per_step_noise_equal=sum(l["noise_sha256"]==r["noise_sha256"] for l,r in pairs),
                             per_step_reasoning_equal=sum(l["reasoning_sha256"]==r["reasoning_sha256"] for l,r in pairs),
                             per_step_control_equal=sum(l["submitted"]==r["submitted"] for l,r in pairs),
                             first_control_equal=x[0]["submitted"]==y[0]["submitted"],
                             maximum_control_discrepancy=float(max(np.max(np.abs(np.asarray(l["submitted"])-r["submitted"])) for l,r in pairs)),
                             measures_equal=a["score"]==b["score"],hdscore_difference=b["score"]["hdscore"]-a["score"]["hdscore"],
                             max_score_discrepancy=max(abs(a["score"][m]-b["score"][m]) for m in a["score"])))
    p1=performance(single,list(left.values()),ROOT/"dsw-density-single-smi.jsonl")
    p2=performance(double,list(right.values()),ROOT/"dsw-density-double-smi.jsonl")
    speed=p2["active_span_fps"]/p1["active_span_fps"]
    return dict(single=p1,double=p2,fps_ratio=speed,paired=evidence,
                all_native_noises_equal=all(t["full_length_equal"] and t["per_step_noise_equal"]==t["lengths"][0] for t in evidence),
                all_controls_exact=all(t["full_length_equal"] and t["per_step_control_equal"]==t["lengths"][0] for t in evidence),
                all_scores_exact=all(t["measures_equal"] for t in evidence))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("single")
    p.add_argument("double")
    a=p.parse_args()
    x=compare(ROOT/a.single,ROOT/a.double)
    out=ROOT/"density-comparison.json"
    out.write_text(json.dumps(x,indent=2)+"\n")
    print(json.dumps({k:v for k,v in x.items() if k!="paired"},indent=2))
