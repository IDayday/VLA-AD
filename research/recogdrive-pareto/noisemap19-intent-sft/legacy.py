"""Optional read-only reanalysis of two existing v1 private traces. CPU only."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
from paired_control import report

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "noisemap19-intent-learning"
ARCHIVE = ROOT / "noisemap19-intent-learning-results"


def check(trace, support, group, natural, refs):
    if trace.shape != (len(group), 2, 8, 6) or not np.isfinite(trace).all():
        raise ValueError("Incomplete traces")
    if not (trace[..., 0] == np.arange(8)).all():
        raise ValueError("Unexpected request order")
    y, f = trace[..., 1], trace[..., 3]
    result = {}
    for name, mask in (("natural", natural), ("turn_only", ~natural)):
        target = refs[name]
        rows = mask.nonzero()[0]
        s = support[rows]
        matched = ((y[rows] == np.arange(8)) & (f[rows] == 1) & s[:, None, :])
        r = report(y[rows], f[rows], s, group[rows])
        for field, value in (("frames", len(rows)), ("multi", r["multi_witness"]),
                             ("requests", s.sum()), ("hits91", matched[:,0].sum()),
                             ("hits137", matched[:,1].sum()), ("both", matched.all(1).sum()),
                             ("two_both", r["paired"]["stable_two_frames"])):
            if int(target[field]) != value:
                raise ValueError(f"Cannot reproduce {name} {field}")
        np.testing.assert_allclose(float(target["pair_both"]), r["paired"]["stable_pair"], atol=1.e-10)
        result[name] = r
    return result


def run(work):
    sys.path.insert(0, str(V1))
    import cache8
    import maneuvers
    rows = cache8.load("eval")
    maneuvers.prepare(rows)
    support = np.stack([r["support"] for r in rows])
    natural = np.array([r["natural"] for r in rows])
    group = np.unique([r["log"] for r in rows], return_inverse=True)[1].ravel()
    with (ARCHIVE/"same_weights_two_keys.csv").open(newline="") as f:
        refs = list(csv.DictReader(f))
    dirs = [work / path for path in ("mf8-repeat-19", "mf8-repeat-19-key137")]
    for d, key in zip(dirs, (91,137)):
        opts = json.loads((d/"options.json").read_text())
        if (opts["mode"], opts["seed"], opts["eval_key"]) != ("repeat", 19, key):
            raise ValueError("Not the archived repeated experiment")
        with np.load(d/"eval.npz", allow_pickle=False) as m:
            np.testing.assert_array_equal(natural, m["natural"])
            np.testing.assert_array_equal(group, m["group"])
    out = {}
    for arm in ("c2", "gt", "multi", "intent", "prior", "joint", "balanced"):
        t = np.stack([np.load(d/arm/"trace.npy", allow_pickle=False)[:,1:9] for d in dirs],1)
        out[arm] = check(t, support, group, natural, {r["layer"]:r for r in refs if r["arm"] == arm})
    return dict(family="v1 frozen base only", seed=19, keys=[91,137], arms=out)


def self_test():
    s = np.ones((2,8),bool)
    t = np.ones((2,2,8,6))
    t[...,0] = t[...,1] = np.arange(8)
    ref = dict(frames=1, multi=1, requests=8, hits91=8, hits137=8, both=8, two_both=1, pair_both=1)
    refs = dict(natural=ref,turn_only=ref)
    data = (s,np.arange(2),np.array([True,False]),refs)
    json.dumps(check(t,*data),allow_nan=False)
    t[0,0,1,3] = 0
    try:
        check(t,*data)
    except ValueError:
        print("PASS: v1 trace layout and archived count checks")
        return
    raise AssertionError("Broken trace accepted")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--self-test", action="store_true")
    o = p.parse_args()
    if o.self_test:
        self_test()
    elif o.work and o.out and not o.out.exists():
        data = run(o.work)
        with o.out.open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False)
    else:
        p.error("Pass --work V1_WORK --out NEW_FILE, or --self-test")
