"""Recheck accepted plans together through the original behavioral validator."""
import os, sys, time, json, multiprocessing as mp
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(os.environ["BANK_ROOT"]) / "behavior19"))
import planner19 as p, stats19b as s
from unittest.mock import patch

W = Path(os.environ["RUN_ROOT"])


def work(i):
    base = [bank[i] for bank in data]
    assert len({x["token"] for x in base}) == 1
    found = {}
    for j, r in enumerate(base):
        for l in r["labels"]:
            h = np.asarray(l["plan"], "f").tobytes()
            if h not in found:
                found[h] = dict(
                    plan=l["plan"], mode=l["mode"], grade=l["grade"], banks=[]
                )
            e = found[h]
            assert e["mode"] == l["mode"] and e["grade"] == l["grade"]
            e["banks"].append(j)
    labels = list(found.values())

    def proposal(x, r):
        return np.array([e["plan"] for e in labels], "f"), ["merged"] * len(labels)

    def validate(x, r, c, z, sig):
        if sig[0] == "change":
            inside = p.sh.contains(r.m.inner[sig[1]], p.sh.points(z[:, :2]))
            ticks.append(int(np.where(~inside)[0][-1] + 1))
        return original(x, r, c, z, sig)

    original = p.validate
    ticks = []
    with patch.object(p, "proposals", proposal), patch.object(
        p, "load_old", lambda i: []
    ), patch.object(p, "validate", validate):
        z = p.solve19(i)
    assert z.get("err", 0) < 1e-6 and len(z["labels"]) == len(labels), (
        len(z["labels"]),
        len(labels),
        z["why"],
    )
    for l, e in zip(z["labels"], labels):
        assert l["mode"] == e["mode"] and l["grade"] == e["grade"]
        l["banks"] = e["banks"]
        if l["mode"].startswith("change"):
            l["entry"] = ticks.pop(0)
            ticks.pop(0)
    assert not ticks
    z["counts"] = [r["n"] for r in base]
    return z


if __name__ == "__main__":
    start = time.monotonic()
    data = [{r["row"]: r for r in s.loadall(k)} for k in ["prior3", "budget3", "hold3"]]
    assert all(x.keys() == data[0].keys() and len(x) == 275 for x in data)
    p.load19()
    with mp.get_context("fork").Pool(6, initializer=p.init) as pool:
        results = list(pool.imap(work, sorted(data[0])))
    (W / "merged.json").write_text(json.dumps(results, default=lambda x: x.item()))
    print("lane seconds", time.monotonic() - start)
