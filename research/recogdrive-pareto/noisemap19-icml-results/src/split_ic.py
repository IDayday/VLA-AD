"""Log-group split. Output private indices outside the repository."""

import json, hashlib, os
from pathlib import Path
import numpy as np


def get(p):
    return json.loads(Path(p).read_bytes())


def dump(p, v):
    b = (
        json.dumps(
            v,
            sort_keys=True,
            indent=1,
            ensure_ascii=False,
            allow_nan=False,
            default=lambda x: x.tolist(),
        )
        + "\n"
    )
    if p.exists():
        assert p.read_text() == b
    else:
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_text(b)


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


X = Path(os.environ["RUN_ROOT"])
old = Path(os.environ["ARCHIVE_ROOT"])
inp = Path(os.environ["NOISE_INPUT"])
bank = Path(os.environ["BANK_ROOT"])
log = lambda r: r["log"].rsplit("_", 2)[0]
if __name__ == "__main__":
    raw = get(bank / "meta/train103.json")
    assert len(raw) == 103288
    prev = [
        q
        for d in (inp, old / "extra")
        for name in ("random", "paired")
        for q in get(d / (name + ".json"))
    ]
    used = {r["token"] for r in prev}
    groups = sorted(set(map(log, raw)))
    unused = set(groups) - set(map(log, prev))
    assert len(groups) == 162 and not unused
    g = np.random.default_rng(2026121902)
    eligible = np.array([j for j, r in enumerate(raw) if r["token"] not in used])
    selected = {}
    manifest = dict(
        base="e29f77bed28f0173c2ad29b79fed4c5fac4611ac",
        seed=2026121902,
        groups=len(groups),
        unused_source_groups=len(unused),
        excluded_tokens=len(used),
        remaining=len(eligible),
        status="development only, archive exposure in every source group",
        splits={},
    )

    def register(name, ids, rate):
        rr = [dict(raw[i], idx=int(i)) for i in ids]
        selected[name] = rr
        manifest["splits"][name] = dict(
            n=len(rr),
            groups=len(set(map(log, rr))),
            inclusion=rate,
            sha256=digest([(r["idx"], r["token"], log(r)) for r in rr]),
        )

    register("natural", g.choice(eligible, 1000, replace=False), 1000 / len(eligible))
    # Additional high-curvature/large-offset stratum defined before any V1 scores.
    curves = [
        int(i)
        for i in eligible
        if abs(raw[i]["gt"][-1][1]) > 3.5 and abs(raw[i]["gt"][-1][2]) > 0.25
    ]
    register("turn", g.choice(curves, 256, replace=False), 256 / len(curves))
    manifest["turn_population"] = len(curves)
    keys = g.permutation(groups)
    for name, block, n in [
        ("pilot", keys[:40], 256),
        ("fit", keys[40:88], 512),
        ("cal", keys[88:118], 256),
        ("eval", keys[118:], 512),
    ]:
        subset = set(block)
        idx = [int(i) for i in eligible if log(raw[i]) in subset]
        register(name, g.choice(idx, n, replace=False), n / len(idx))
    for part in ("cal", "test", "extra"):
        ids = (
            get(old / "P3/P3.1/indices.json")[part]
            if part != "extra"
            else list(range(91))
        )
        r = get((old / "extra" if part == "extra" else inp) / "paired.json")
        manifest["splits"]["grid_" + part] = dict(
            n=len(ids),
            sha256=digest([r[i]["token"] for i in ids]),
            inclusion="archived",
        )
    dump(X / "samples.json", selected)
    dump(X / "split.json", manifest)
    print(json.dumps(manifest, indent=1))
