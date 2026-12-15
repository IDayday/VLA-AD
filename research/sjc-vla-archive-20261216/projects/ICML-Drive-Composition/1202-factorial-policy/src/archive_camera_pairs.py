"""Export path-free original ReCogDrive camera-inferred plans in the paired NAVTEST order."""
import hashlib
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]
out=root/"delivery/replication"
folder=root/"results/public_recog/tune-calibration/dlc-joint/TEST"
accepted=json.loads((folder/"acceptance.json").read_bytes())
assert accepted["status"]=="accepted" and accepted["scenes"]==12146 and accepted["predictions"]==24292
items={}
for file in sorted(folder.glob("rank-*/[0-9]*.json")):
    payload=file.read_bytes()
    assert hashlib.sha256(payload).hexdigest()==file.with_suffix(".sha256").read_text().strip()
    for row in json.loads(payload):
        token=row["token"]
        if token in items:raise ValueError("Repeated token")
        items[token]=(row["log_name"],np.asarray(row["il"],dtype=float),np.asarray(row["rl"],dtype=float))
with np.load(out/"qwen-navtest-pairs.npz",allow_pickle=False) as qwen:
    tokens,logs=qwen["token"],qwen["log"]
if set(items)!=set(tokens) or any(items[t][0]!=log for t,log in zip(tokens,logs,strict=True)):
    raise ValueError("Cannot align camera-derived plans to official source locations")
a=np.stack([items[t][1] for t in tokens]);b=np.stack([items[t][2] for t in tokens])
assert a.shape==b.shape==(12146,8,3) and np.isfinite(a).all() and np.isfinite(b).all()
target=out/"recog-camera-navtest-pairs.npz"
np.savez_compressed(target,token=tokens,log=logs,supervised=a,reinforced=b)
target.with_suffix(".json").write_text(json.dumps(dict(model="Released 2B ReCogDrive IL and RL with a fresh shared InternVL front-camera pass",
                 observations=len(tokens),native_horizon_seconds=4.,interval_seconds=.5,egoframe="x forward, y left, yaw counterclockwise",
                 original_test_protocol_sha256=accepted["protocol_sha256"],
                 filesha256=hashlib.sha256(target.read_bytes()).hexdigest()),indent=2)+"\n")
