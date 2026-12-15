"""Fit ReCogDrive horizon corrections exclusively to TUNE outputs and past timestamps."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from frontend import OUT,ROSTER
import infer
sys.path.insert(0,str(infer.ROOT/"src/calibration"))
from policy import CONSTRAINT,corrected_speeds,fit_coefficients,interval_weights,step_speeds


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--name",default="dlc-raw")
    args=p.parse_args()
    source=OUT/args.name
    gate=json.loads((source/"acceptance.json").read_bytes())
    proto=json.loads((source/"protocol.json").read_bytes())
    if gate["status"]!="accepted" or gate["scenes"]!=4096 or proto["split"]!="TUNE" or proto["roster_sha256"]!=infer.filehash(ROSTER):
        raise ValueError("Fit requires the accepted independent TUNE cohort")
    order=json.loads(ROSTER.read_bytes())["rows"]
    predictions={}
    shard_hashes={}
    for f in sorted(source.glob("rank-*/[0-9]*.json")):
        data=f.read_bytes()
        h=infer.sha(data)
        if f.with_suffix(".sha256").read_text().strip()!=h:
            raise ValueError("Changed TUNE plans")
        shard_hashes[str(f)]=h
        for row in json.loads(data):
            t=row["token"]
            if t in predictions or row["seed"]!=infer.seed_for(t):
                raise ValueError("Changed per-token seed or duplicate TUNE sample")
            predictions[t]=row
    tokens=[r["token"] for r in order]
    if set(tokens)!=predictions.keys():
        raise ValueError("Incomplete TUNE predictions")
    idx={t:i for i,t in enumerate(tokens)}
    seen={}
    for token,r in predictions.items():
        seen[r["log_name"],r["frame_index"]]=token
    pairs=[]
    for t in tokens:
        row=predictions[t]
        previous=seen.get((row["log_name"],row["frame_index"]-1))
        if previous is None:
            continue
        if previous!=row["previous_token"] or row["prior_us"]!=predictions[previous]["current_us"]:
            raise ValueError("Misaligned TUNE frame pair")
        gap=row["current_us"]-row["prior_us"]
        if abs(gap-500000)<=25000:
            pairs.append((idx[t],idx[previous],gap))
    cur,prev,dt=np.array(pairs).T
    sp=step_speeds(np.stack([predictions[r]["rl"] for r in tokens]))
    fit_one("fit.json",sp,cur,prev,dt,order,source,shard_hashes,20261202)
    # Match observations exactly for the second cross-policy control.
    sys.path.insert(0,str(infer.ROOT/"src"))
    from inputs_v1 import selected_rows,source_groups,qwen_rows
    selected,_=selected_rows("TUNE",tokens)
    plans={}
    qwen_sources={}
    for group in source_groups("TUNE",selected,["rl"],64):
        data=qwen_rows(group,["rl"],20261122)
        plans.update({token:value[0] for (token,model),value in data.items()})
        qwen_sources[str(group["qwen_path"])]=group["qwen_sha256"]
    if plans.keys()!=set(tokens):
        raise ValueError("Missing matched Qwen anchor")
    sp=step_speeds(np.stack([plans[r] for r in tokens]))
    fit_one("qwen-matched-fit.json",sp,cur,prev,dt,order,source,qwen_sources,20261122)


def fit_one(filename,sp,cur,prev,dt,order,source,shard_hashes,seed):
    coef,diag=fit_coefficients(sp,cur,prev)
    actual,raw_diag=fit_coefficients(sp,cur,prev,interval_weights(dt*1e-6))
    exact=dt==500000
    coef["actual"]=actual["phase"]
    diag["actual"]=raw_diag["phase"]
    # Only six pairs have a gap exactly equal to 0.500000 s; expose rank failures as a sensitivity outcome.
    try:
        exact_coefs,exact_diag=fit_coefficients(sp,cur[exact],prev[exact])
        coef["exact"]=exact_coefs["phase"]
        diag["exact"]=exact_diag["phase"]
    except ValueError as error:
        if "rank deficient" not in str(error):
            raise
        diag["exact"]={"status":"unidentified","reason":"rank deficient in the exact gap cohort"}
    for name,block in coef.items():
        if not np.allclose(block@CONSTRAINT.T,0,atol=1e-9,rtol=0):
            raise ValueError("TUNE fit changed level or trend")
        fitted,gain=corrected_speeds(sp,block)
        diag.setdefault(name,{}).update(rms_speed=float(np.sqrt(np.mean((fitted[cur,:-1]-fitted[prev,1:])**2))),
                                      gain_reduced=int((gain<1-1e-12).sum()))
    out=OUT/filename
    value=dict(status="accepted",split="TUNE",model="owl10/ReCogDrive-2B-RL" if filename=="fit.json" else "Qwen-Drive-RL",seed=seed,scenes=len(order),pairs=len(cur),exact_pairs=int(sum(exact)),
               original_sessions=len({r["session"] for r in order}),test_session_overlap=0,roster_sha256=infer.filehash(ROSTER),
               raw_protocol_sha256=infer.filehash(source/"protocol.json"),policy_sha256=infer.filehash(infer.ROOT/"src/calibration/policy.py"),
               baseline_overlap_rms=float(np.sqrt(np.mean((sp[cur,:-1]-sp[prev,1:])**2))),
               diagnostics=diag,sources=shard_hashes,coefficients={name:m.tolist() for name,m in coef.items()})
    if out.exists() and json.loads(out.read_bytes())!=value:
        raise ValueError("Earlier fitted coefficient identity changed")
    infer.write(out,value)
    print(f"Accepted {len(order)} calibration anchors, {len(cur)} adjacent pairs",flush=True)


if __name__=="__main__":
    main()
