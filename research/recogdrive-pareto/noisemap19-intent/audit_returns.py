"""Read-only paired return accounting for private deploy/eval shards at 82eba6d."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from reanalyse import read

FIELDS = [1, 2, 4, 5, 6]
NAMES = ["NC", "DAC", "TTC", "comfort", "DDC"]


def describe(y, keys, method):
    if y.ndim != 4 or y.shape[-2:] != (len(keys),7) or keys[0] != "base":
        raise ValueError("expected [frames, repetitions, arms, seven scores]")
    indices = [keys.index(method.replace("@", str(i))) for i in range(3)]
    base = y[:, :, :1].astype(float)
    arm = y[:, :, indices].astype(float)
    if not (np.isfinite(base).all() and np.isfinite(arm).all()):
        raise ValueError("invalid score")
    f0 = base[..., FIELDS] >= .999999
    f1 = arm[..., FIELDS] >= .999999
    ids = 2*f0.all(-1).astype(int)+f1.all(-1).astype(int)
    delta = arm[..., 0]-base[..., 0]
    out = dict(frame_count=len(y), paired_draw_seed_cells=delta.size,
               PDMS_points=float(100*delta.mean()), cells={})
    for i, key in enumerate(("fail_fail","fail_pass","pass_fail","pass_pass")):
        mask = ids == i
        out["cells"][key] = dict(count=int(mask.sum()), frames=int(mask.any((1,2)).sum()),
                                 PDMS_points=float(100*delta[mask].sum()/delta.size),
                                 EP_pct_points=float(100*(arm[...,3]-base[...,3])[mask].sum()/delta.size))
    out["new_subscore_failures_overlapping"] = dict(
        zip(NAMES, (f0 & ~f1).sum((0,1,2)).tolist()))
    out["per_seed_PDMS_points"] = (100*delta.mean((0,1))).tolist()
    return out, delta.mean(axis=1)


def audit(path):
    rr = json.loads((path/"samples.json").read_text())["eval"]
    index = [(r["idx"],r["token"],r["log"].rsplit("_",2)[0]) for r in rr]
    digest = hashlib.sha256(json.dumps(index, sort_keys=True, separators=(",",":")).encode()).hexdigest()
    if digest != read("split.json")["splits"]["eval"]["sha256"]:
        raise ValueError("wrong evaluation cohort")
    path = path/"deploy/eval"
    keys = json.loads((path/"arms.json").read_text())
    files = sorted(path.glob("*.npz"))
    if len(files) != 16 or len(keys)!=407 or len(set(keys))!=407:
        raise ValueError("wrong shard or arm count")
    records = {}
    for filename in files:
        with np.load(filename, allow_pickle=False) as z:
            if not np.max(z["error"]) < .001:
                raise ValueError("native parity")
            for i,t,y in zip(z["idx"],z["token"],z["score"],strict=True):
                if i in records:
                    raise ValueError("duplicate sample")
                records[i] = (t,y)
    if len(records)!=len(rr) or not all(records[i][0]==t for i,t,_ in index):
        raise ValueError("invalid join")
    y = np.stack([records[i][1] for i,_,_ in index]).reshape(len(rr),4,len(keys),7)
    groups = np.unique([g for _,_,g in index],return_inverse=True)[1].ravel()
    c = read("P2/comparison.json")
    methods = dict(cross=c["primary"],short=c["trial"],reference=c["reference"],
                   tilt="cross_@_4_prefix_tilt")
    out = {}
    for name, method in methods.items():
        item, frame_delta = describe(y,keys,method)
        if name != "tilt":
            if len(c["by_log"]) != len(np.unique(groups)):
                raise ValueError("wrong log groups")
            for j, row in enumerate(c["by_log"]):
                if (groups==j).sum() != row["n"]:
                    raise ValueError("wrong log sizes")
                np.testing.assert_allclose(frame_delta[groups==j].sum(0),row[name],atol=1e-5)
        elif abs(item["PDMS_points"]-100*c["tilt"]["4"][1])>1e-5:
            raise ValueError("wrong tilt aggregate")
        out[name] = item
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive",type=Path,help="original RUN_ROOT of 82eba6d")
    print(json.dumps(audit(parser.parse_args().archive),indent=2,allow_nan=False))
