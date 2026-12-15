"""Reconstruct arm/rank/time exposure from completed attempts and original 16-card claims."""
from collections import Counter,defaultdict
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

import numpy as np

TASK=Path(__file__).resolve().parents[2]
LOGS=TASK/"logs/hug"
QUEUE=Path("/mnt/workspace/compute-pool/pools/main")
PREFIX="icml-drive-composition-1202-"

def read(p): return json.loads(p.read_bytes())
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def write(p,v):
    t=p.with_suffix(".tmp");t.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n");t.replace(p)
def utc(t):
    return datetime.fromtimestamp(t,timezone.utc).isoformat(timespec="milliseconds")

def describe(values):
    if not values:return None
    raw=np.asarray(values)
    return dict(n=len(raw),min=float(raw.min()),q25=float(np.quantile(raw,.25)),median=float(np.median(raw)),mean=float(raw.mean()),q75=float(np.quantile(raw,.75)),p90=float(np.quantile(raw,.90)),max=float(raw.max()))

def paired(a,b,rec_ids=None):
    a={r["reconstruction"]:r for r in a}
    b={r["reconstruction"]:r for r in b}
    keys=sorted(set(a)&set(b)) if rec_ids is None else sorted(rec_ids)
    pairs=[]
    for k in keys:
        x,y=a[k],b[k]
        x0,x1=x["start_epoch_approx"],x["end_epoch_approx"]
        y0,y1=y["start_epoch_approx"],y["end_epoch_approx"]
        pairs.append(dict(reconstruction=k,same_gpu=x["uuid"]==y["uuid"],same_rank=x["rank"]==y["rank"],
            ranks=[x["rank"],y["rank"]],same_mod4=x["rank"]%4==y["rank"]%4,
            absolute_start_gap_s=abs(x0-y0),signed_start_gap_s=x0-y0,absolute_midpoint_gap_s=abs((x0+x1-y0-y1)/2),
            overlap_s=max(0.,min(x1,y1)-max(x0,y0)),executed_jerk_difference=(x["p95_abs_jerk_mps3"]-y["p95_abs_jerk_mps3"]) if None not in (x["p95_abs_jerk_mps3"],y["p95_abs_jerk_mps3"]) else None,
            hd_difference=x["hdscore"]-y["hdscore"]))
    def subgroup(items):
        j=[t["executed_jerk_difference"] for t in items if t["executed_jerk_difference"] is not None]
        return dict(n=len(items),jerk_n=len(j),mean_jerk_difference=float(np.mean(j)) if j else None,
                    mean_hd_difference=float(np.mean([t["hd_difference"] for t in items])) if items else None)
    return dict(n=len(pairs),same_gpu=sum(p["same_gpu"] for p in pairs),same_rank=sum(p["same_rank"] for p in pairs),
        same_mod4=sum(p["same_mod4"] for p in pairs),overlap=sum(p["overlap_s"]>0 for p in pairs),
        start_within_60s=sum(p["absolute_start_gap_s"]<=60 for p in pairs),start_within_300s=sum(p["absolute_start_gap_s"]<=300 for p in pairs),
        absolute_start_gap_seconds=describe([p["absolute_start_gap_s"] for p in pairs]),absolute_midpoint_gap_seconds=describe([p["absolute_midpoint_gap_s"] for p in pairs]),
        signed_start_gap_seconds=describe([p["signed_start_gap_s"] for p in pairs]),first_arm_starts_later=sum(p["signed_start_gap_s"]>0 for p in pairs),
        descriptive_only=dict(overlapping=subgroup([t for t in pairs if t["overlap_s"]>0]),
            nonoverlapping=subgroup([t for t in pairs if t["overlap_s"]==0]),starts_within_60s=subgroup([t for t in pairs if t["absolute_start_gap_s"]<=60]),
            starts_more_than_60s=subgroup([t for t in pairs if t["absolute_start_gap_s"]>60]),same_gpu=subgroup([t for t in pairs if t["same_gpu"]]),
            different_gpu=subgroup([t for t in pairs if not t["same_gpu"]])),pairs=pairs)

def audit(run,short_task):
    root=LOGS/run
    acceptance=root/"acceptance.json";target=root/"rank-time-exposure.json"
    files=sorted(root.glob("worker-*.log"))
    identity=dict(analysis_code_sha256=sha(Path(__file__).resolve()),acceptance=sha(acceptance),rank_logs={f.name:sha(f) for f in files})
    if target.is_file() and read(target).get("source_sha256")==identity:
        return read(target)
    receipts=read(acceptance)["receipts"]
    receipt={(r["case"]["scenario_id"],r["case"]["arm"]):r for r in receipts}
    rank={}
    for file in files:
        slot=int(file.stem.split("-")[1])
        for line in file.open(errors="replace"):
            words=line.split(" ",3)
            if len(words)!=4 or not words[2].isdigit() or not words[3].startswith("{"):continue
            k=(words[0],words[1])
            if k not in receipt:continue
            if k in rank or int(words[2])!=receipt[k]["frames"]:
                raise ValueError(f"Duplicate or mismatched actual rank log row {k}")
            rank[k]=slot
    if set(rank)!=set(receipt):
        raise ValueError(f"Rank logs do not identify all {len(receipt)} completed episodes in {run}")
    job=PREFIX+short_task
    claim=read(QUEUE/"claims"/job/"STARTED.json");terminal=read(QUEUE/"results"/(job+".json"))
    claim_devices=claim["allocation"]["devices"]
    if len(claim_devices)!=16 or terminal["returncode"]!=0:
        raise ValueError("Unexpected allocation")
    rows=[]
    for r in receipts:
        c=r["case"]; d=Path(r["episode"]);k=c["scenario_id"],c["arm"];slot=rank[k]
        raw=read(d/"COMPLETE.json")
        if raw["frames"]!=r["frames"] or raw["seed"]!=c["seed"]:
            raise ValueError("Rank attachment differs from completed attempt")
        end=(d/"COMPLETE.json").stat().st_mtime
        elapsed=float(raw["episode_seconds"]);start=end-elapsed
        with (d/"factor-plans.jsonl").open() as f:
            v=np.array([json.loads(l)["ego_speed"] for l in f])
        rows.append(dict(reconstruction=c["reconstruction"],scenario_id=c["scenario_id"],dataset=c["dataset"],
            seed=c["seed"],arm=c["arm"],rank=slot,claim_device_index=claim_devices[slot],uuid=raw["device"]["uuid"],
            start_epoch_approx=start,end_epoch_approx=end,start_utc_approx=utc(start),end_utc_approx=utc(end),episode_seconds=elapsed,
            hdscore=r["score"]["hdscore"],p95_abs_jerk_mps3=float(np.quantile(np.abs(np.diff(v,n=2))/.25**2,.95)) if len(v)>2 else None))
    arms=sorted({r["arm"] for r in rows})
    byarm={a:[r for r in rows if r["arm"]==a] for a in arms}
    contingency={}
    for a,values in byarm.items():
        counts=Counter(r["rank"] for r in values);classes=Counter(r["rank"]%4 for r in values)
        contingency[a]=dict(rank_count=[counts[i] for i in range(16)],rank_mod_four_count=[classes[i] for i in range(4)],
            rank_mod_number_of_arms_count=[sum(n for rank,n in counts.items() if rank%len(arms)==i) for i in range(len(arms))],
            distinct_worker_ranks=len(counts),distinct_physical_ppus=len({r["uuid"] for r in values}))
    rank2gpu={str(i):sorted({r["uuid"] for r in rows if r["rank"]==i}) for i in range(16)}
    active=[v for v in rank2gpu.values() if v]
    if len({z for vs in active for z in vs})!=len(active) or any(len(v)!=1 for v in active):
        raise ValueError("Active worker rank and physical UUID mapping is not one-to-one")
    allpairs={}
    for a,b in (("ba","bb"),("aa","bb"),("ab","bb"),("phase_rl","bb"),("anchored","bb"),("ba","anchored"),("free_clock","anchored"),("bba","aab")):
        if a in byarm and b in byarm:allpairs[a+"_minus_"+b]=paired(byarm[a],byarm[b])
    references={"replay16-a1":[("bb","bb","repeat_minus_original_bb")],
        "projection81-a1":[(a,"bb",a+"_minus_original_bb") for a in byarm],
        "calibrated81-a1":[("phase_rl","bb","phase_rl_minus_original_bb")],
        "clock81-a1":[(a,"bb",a+"_minus_original_bb") for a in byarm],
        "pace81-a1":[("bba","bb","bba_minus_original_bb"),("bba","ba","bba_minus_original_ba"),
                     ("aab","aa","aab_minus_original_aa"),("aab","ab","aab_minus_original_ab")],
        "uncapped16-a1":[("bb","bb","uncapped_bb_minus_original_bb")]}
    if run in references:
        original=audit("h81-a1","hug81-factorial-a1")
        for a,b,label in references[run]:
            allpairs[label]=paired(byarm[a],[r for r in original["episode_assignments"] if r["arm"]==b])
    if run=="uncapped-ba16-a1":
        previous=audit("uncapped16-a1","hug16-uncapped-a1")
        orig=audit("h81-a1","hug81-factorial-a1")
        allpairs["new_uncapped_ba_minus_earlier_uncapped_bb"]=paired(byarm["ba"],[r for r in previous["episode_assignments"] if r["arm"]=="bb"])
        allpairs["new_uncapped_ba_minus_official_ba"]=paired(byarm["ba"],[r for r in orig["episode_assignments"] if r["arm"]=="ba"])
    if run=="uncapped-bba16-a1":
        for arm,oldrun,task in (("ba","uncapped-ba16-a1","hug16-uncapped-ba-a1"),("bb","uncapped16-a1","hug16-uncapped-a1")):
            previous=audit(oldrun,task)
            old=[r for r in previous["episode_assignments"] if r["arm"]==arm]
            p=paired(byarm["bba"],old)
            if arm=="ba":
                if p["same_rank"]!=16 or p["same_gpu"]!=16:
                    raise ValueError("BBA did not use the same rank and physical GPU as paired uncapped BA")
                for slot in range(16):
                    receipt=read(root/f"rank-{slot:02}/matched-assignment.json")
                    observed=sorted((r for r in byarm["bba"] if r["rank"]==slot),key=lambda r:r["end_epoch_approx"])
                    baseline=sorted((r for r in old if r["rank"]==slot),key=lambda r:r["end_epoch_approx"])
                    if [r["scenario_id"] for r in observed]!=receipt['scenario_ids'] or [r["scenario_id"] for r in baseline]!=receipt['scenario_ids']:
                        raise ValueError("Per-rank ordering differs from uncapped BA")
            allpairs["uncapped_bba_minus_uncapped_"+arm]=p
    outcome=dict(source_sha256=identity,unused_claimed_ranks=[int(k) for k,v in rank2gpu.items() if not v],episode_count=len(rows),gpu_model=raw["device"]["device"],node=terminal["node"],
        task_started_utc=claim["time"],task_ended_utc=terminal["time"],worker_rank_uuids=rank2gpu,
        contingency=contingency,paired_timing=allpairs,episode_assignments=rows,
        scope="Worker assignment from the existing log line for each accepted attempt, linked to the physical PPU UUID in its COMPLETE receipt. Approximate start = COMPLETE file modification time minus stored simulator duration, which includes resetting and scoring. Host core scheduling, per-call wall-clock exposure and solve iteration counts were not recorded. Overlapping intervals need not imply concurrent exact decisions. Time-window subgroup contrasts are descriptive and not a bias correction.")
    write(target,outcome)
    return outcome
