"""Export sufficient training inputs to refit the horizon-bias controls with NumPy."""
import gzip
import hashlib
import json
import shutil
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/"delivery/replication"
BASE=ROOT/"results/public_recog/tune-calibration"
sys.path.insert(0,str(ROOT/"src/calibration"))
from policy import fit_coefficients,step_speeds


def main():
    policy=ROOT/"src/calibration/policy.py"
    shutil.copyfile(policy,DEST/"horizon_bias.py")
    qwen={}
    for shard in sorted((ROOT/"results/yield-clock/yield-v2-tune/inputs").glob("*.jsonl.gz")):
        with gzip.open(shard,"rt") as stream:
            for row in map(json.loads,stream):
                qwen[row["token"]]=2*np.diff(row["raw_cumulative_m"],prepend=0.)
    pairs={r["current"]:r["prior"] for r in map(json.loads,(ROOT/"results/calibration/fit-v2/pairs.jsonl").read_text().splitlines())}
    raw={}
    for shard in sorted((BASE/"dlc-joint/TUNE").glob("rank-*/[0-9]*.json")):
        payload=shard.read_bytes()
        if hashlib.sha256(payload).hexdigest()!=shard.with_suffix(".sha256").read_text().strip():
            raise ValueError("Raw frontend shard failed integrity check")
        for row in json.loads(payload):
            if row["token"] in raw:raise ValueError("Repeated camera anchor")
            raw[row["token"]]=row
    if (len(qwen),len(pairs),len(raw))!=(17475,14386,4096):
        raise ValueError("Expected training populations are incomplete")
    small_pairs={k:v["previous_token"] for k,v in raw.items() if v["previous_token"] in raw
                 and 475000<=v["current_us"]-v["prior_us"]<=525000}
    for now,past in small_pairs.items():
        if raw[now]["prior_us"]!=raw[past]["current_us"] or raw[now]["log_name"]!=raw[past]["log_name"]:
            raise ValueError("Previous image is inconsistent with calibration pairing")
    if len(small_pairs)!=3571:raise ValueError("Matched calibration pairs differ")
    datasets=[
        ("qwen_full",qwen,pairs,ROOT/"results/calibration/fit-v2/fit.json"),
        ("recog_camera",{k:step_speeds(v["rl"]) for k,v in raw.items()},small_pairs,BASE/"fit.json"),
        ("qwen_matched",{k:qwen[k] for k in raw},small_pairs,BASE/"qwen-matched-fit.json"),
    ]
    arrays={}
    fits={}
    for name,speeds,prev,receipt in datasets:
        tokens=sorted(speeds)
        index={t:i for i,t in enumerate(tokens)}
        current=sorted(prev)
        v=np.stack([speeds[t] for t in tokens])
        now=np.array([index[t] for t in current],dtype=np.int32)
        old=np.array([index[prev[t]] for t in current],dtype=np.int32)
        coefficients,_=fit_coefficients(v,now,old)
        original=json.loads(receipt.read_bytes())
        assert original["policy_sha256"]==hashlib.sha256(policy.read_bytes()).hexdigest()
        errors={k:float(np.max(np.abs(value-np.array(original["coefficients"][k])))) for k,value in coefficients.items()}
        if max(errors.values())>1e-10:raise ValueError((name,errors))
        arrays.update({name+"_speed":v,name+"_current":now,name+"_previous":old})
        fits[name]={"scenes":len(tokens),"pairs":len(now),"maximum_refit_errors":errors,
                    "coefficients":{k:original["coefficients"][k] for k in coefficients}}
    target=DEST/"calibration-speeds.npz"
    np.savez_compressed(target,**arrays)
    (DEST/"calibration.json").write_text(json.dumps({"sha256":hashlib.sha256(target.read_bytes()).hexdigest(),
                                                    "fits":fits},indent=2)+"\n")


if __name__=="__main__":
    main()
