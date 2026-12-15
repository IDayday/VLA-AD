"""Export the main frozen checkpoint action pairs without imagery or hidden states."""
from pathlib import Path
import gzip
import json
import hashlib

import numpy as np
from inputs_v1 import selected_rows,source_groups,paired
root=Path(__file__).resolve().parents[1]
def main():
    rows,binding=selected_rows("TEST")
    cases={}
    for group in source_groups("TEST",rows,["il","rl"],32):
        for r,a,b,xa,xb,s in paired(group,["il","rl"],20261122):
            if r["token"] in cases:raise ValueError("duplicate")
            cases[r["token"]]=(r["log_name"],np.concatenate([a,xa]),np.concatenate([b,xb]))
    keys=sorted(cases)
    if len(keys)!=12146:raise ValueError("coverage")
    logs,a,b=zip(*(cases[k] for k in keys))
    out=root/"delivery/replication/qwen-navtest-pairs.npz"
    np.savez_compressed(out,token=np.asarray(keys),log=np.asarray(logs),supervised=np.stack(a),reinforced=np.stack(b),
                        seed=20261122,dt=.5,scored_knots=8)
    out.with_suffix(".json").write_text(json.dumps({"cases":len(keys),"filesha256":hashlib.sha256(out.read_bytes()).hexdigest(),
                                    "manifest_sha256":binding,"input":"Qwen-Drive-1.0-4B, reasoning-conditioned, common noise",
                                    "shape":"scene x 10 future knots x (forward, left, relative yaw), 2 Hz"},indent=2))
if __name__=="__main__":main()
