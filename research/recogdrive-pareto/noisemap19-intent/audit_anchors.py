"""Read 82eba6d's private library + event labels. Print aggregate counts only.

No observation editing, feasibility claims or interpolation labels are generated.
The scalar is four-second PLANNED path length, not map progress or tracked travel.
"""
import argparse
from collections import Counter
from pathlib import Path
import json
import numpy as np


def separated(values, spacing):
    """Largest cardinality subset of scalars spaced at least spacing apart."""
    if spacing <= 0 or not np.isfinite(spacing):
        raise ValueError("positive finite spacing required")
    selected = []
    for v in sorted(values):
        if not np.isfinite(v):
            raise ValueError("nonfinite value")
        if not selected or v-selected[-1] >= spacing:
            selected.append(float(v))
    return selected


def lengths(p):
    if p.ndim != 3 or p.shape[1:] != (8,3) or not np.isfinite(p).all():
        raise ValueError("expected finite [slots,8,3] plans")
    return np.linalg.norm(np.diff(p[..., :2].astype(float), axis=1,
                                  prepend=np.zeros((len(p),1,2))), axis=-1).sum(1)


def assess(p, event, counts):
    n = int(sum(counts))
    if n != len(p) or len(counts) != 2 or min(counts) < 0:
        raise ValueError("library shape mismatch")
    if n and list(counts) != list(event["n"]):
        raise ValueError("bank boundaries changed")
    f = np.asarray(event.get("F", []), bool)
    lane = np.asarray(event.get("corridor", []), int)
    if f.shape != (n,) or lane.shape != (n,):
        raise ValueError("event shape mismatch")
    s = lengths(p)
    c = Counter(frames=1, plans=n, passed=int(f.sum()),
                known=int((f & (lane >= 0)).sum()), two_F=int(f.sum()>=2))
    cut = counts[0]
    diverse = {}
    for label, mask in [("nav", np.arange(n)<cut), ("sta", np.arange(n)>=cut),
                        ("union", np.ones(n,bool))]:
        keep = f & mask & (lane>=0)
        distinct = np.unique(lane[keep])
        diverse[label] = len(distinct)>=2
        c[label+"_distinct"] = int(diverse[label])
        groups = [s[keep & (lane==j)] for j in distinct]
        for gap in (.5, 1., 2.):
            key = label+"_spacing_"+str(gap)
            best = max((len(separated(g,gap)) for g in groups), default=0)
            for k in (2,3,5):
                c[key+"_ge"+str(k)] = int(best>=k)
            # A mid witness in the same final corridor is only a screening proxy.
            found = False
            for g in groups:
                near = np.abs(g-(g.min()+g.max())/2) <= .10*(g.max()-g.min())
                ok = (g-g.min() >= gap) & (g.max()-g >= gap)
                found |= bool(np.any(near & ok))
            c[key+"_near_mid"] = int(found)
    c["cross_only"] = int(diverse["union"] and not (diverse["nav"] or diverse["sta"]))
    return c


def audit(path, check=True):
    samples = json.loads((path/"samples.json").read_text())
    events = {}
    for file in sorted((path/"events").glob("*.json")):
        for e in json.loads(file.read_text()):
            i = int(e["idx"])
            if i in events:
                raise ValueError("duplicate event")
            events[i] = e
    out = {}
    with np.load(path/"library.npz", allow_pickle=False) as lib:
        for split in ("natural", "turn"):
            ids = [int(r["idx"]) for r in samples[split]]
            if len(set(ids)) != len(ids):
                raise ValueError("duplicate sample")
            total = Counter()
            for i in ids:
                total.update(assess(lib[str(i)], events[i], lib["n"+str(i)].tolist()))
            out[split] = dict(sorted(total.items()))
    if check:
        for split, expected in [("natural",[1000,15002,14397,907,46,329,389]),
                                ("turn",[256,2197,2149,194,5,53,68])]:
            actual = [out[split][k] for k in ("frames","plans","passed","two_F","nav_distinct",
                                               "sta_distinct","union_distinct")]
            if actual != expected:
                raise ValueError("archive counts disagree: "+str(actual))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive",type=Path,help="original 82eba6d RUN_ROOT")
    args = p.parse_args()
    print(json.dumps(audit(args.archive), indent=2))
