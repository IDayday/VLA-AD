"""Audit all original path replays and summarize command failure types. Export real paired trajectories."""

from analysis19 import *
import re

totals = 0
audit = {}
for p in ["base1", "inv2", "native1", "ctrl1", "ctrl2"]:
    for s in "AB":
        src = D / p / s
        a = read(D / "verify" / p / s / "pass.json")
        assert a["lanes"] == 0 and max(a["maxdiff"]) < 1e-6 and a["maxxy"] < 1e-5
        assert (src / "OK").exists()
        log = (src / "node.log").read_text(errors="replace")
        assert "exit 0" in log and not "Traceback" in log
        a.update(fallback=log.count("FALLBACK"), checks=0, scalar=0, err=0)
        ids = []
        for i in range(16):
            with (
                np.load(src / f"{i:02d}.npz") as r,
                np.load(D / "verify" / p / s / f"{i:02d}.npz") as v,
            ):
                assert (
                    r["score"].shape == v["score"].shape and np.isfinite(r["p"]).all()
                )
                assert np.max(abs(r["score"] - v["score"])) < 1.0e-6
                assert np.array_equal(r["lane"], v["lane"])
                assert np.max(abs(r["xy"] - v["xy"])) < 1.0e-5
                a["checks"] += int(r["checked"].sum())
                a["scalar"] += 2 * int((r["scalar_error"] >= 0).sum())
                a["err"] = max(a["err"], float(r["scalar_error"].max()))
                ids.extend(r["token"].tolist())
        assert len(set(ids)) == len(ids) == a["n"]
        totals += a["plans"]
        audit[p + s] = a
assert totals == 2048784
(O / "checks.json").write_text(json.dumps(dict(total=totals, runs=audit), indent=2))
print(
    totals,
    sum(r["scalar"] for r in audit.values()),
    max(r["err"] for r in audit.values()),
    sum(r["fallback"] for r in audit.values()),
)
a = arrays("base1", "B", pair)
b = arrays("inv2", "B", pair)
h = arrays("native1", "B", pair)
v = coverage(a)
z = ok(b["score"][:, :4])
e = ade(tgt, b["p"][:, :4])
recover = (e <= 0.5) & z & ~v["hit64"] & v["valid"]
assert recover.sum() == 4087
pp = h["p"][:, 16:80].reshape(N, 4, 16, 8, 3)
vv = ok(h["score"][:, 16:80]).reshape(N, 4, 16)
hit = (ade(pp, tgt[:, :, None]) <= 0.5) & vv
print("transfer", hit[recover].sum(), hit[recover].any(1).sum())


def export(i, j):
    def simplify(x):
        return np.round(x[..., :2].astype(float), 3).tolist()

    def point(p, s):
        return dict(
            plan=simplify(p),
            score=round(float(100 * s[0]), 2),
            passes=bool(ok(s)),
            ade=round(float(ade(p, tgt[i, j])), 3),
        )

    p = a["p"][i, :64]
    k = np.argmin(ade(p, tgt[i, j]))
    return dict(
        token=pair[i]["token"],
        idx=pair[i]["idx"],
        label=int(j),
        library="Nav" if j < 2 else "DriveSTA",
        target=point(tgt[i, j], a["score"][i, 112 + j]),
        prior=point(p[k], a["score"][i, k]),
        center=point(b["p"][i, j], b["score"][i, j]),
        native=[point(pp[i, j, l], h["score"][i, 16 + 16 * j + l]) for l in range(16)],
        plans=simplify(p),
    )


examples = []
for j in range(4):
    for cat, condition in [
        (
            "recovered",
            recover[:, j]
            & ~hit[:, j].any(1)
            & (v["nearest"][:, j] > 2)
            & (e[:, j] < 0.3),
        ),
        ("missed", v["valid"][:, j] & (e[:, j] > 1)),
        ("prior", v["valid"][:, j] & v["hit64"][:, j]),
    ]:
        ids = np.flatnonzero(condition)
        if len(ids):
            i = ids[np.argmax(abs(tgt[ids, j, -1, 1]))]
            examples.append(dict(group=cat, **export(i, j)))
for i, j in np.argwhere(recover & hit.any(2)):
    examples.append(dict(group="transfer", **export(i, j)))
(O / "cases.json").write_text(json.dumps(examples, separators=(",", ":")))
ctrl = {}
pred = {}
scores = {}
for phase, slot, name in [
    ("ctrl1", "A", "initial"),
    ("ctrl1", "B", "explicit"),
    ("ctrl2", "A", "fourth"),
    ("ctrl2", "B", "all"),
]:
    out = []
    for i in range(16):
        with np.load(D / "verify" / phase / slot / f"{i:02d}.npz") as u:
            out.append((u["idx"], u["score"]))
    idx = np.concatenate([t[0] for t in out])
    arr = np.concatenate([t[1] for t in out]).reshape(-1, 4, 13, 7)
    lut = {r["idx"]: i for i, r in enumerate(pair)}
    pick = np.array([lut[i] for i in idx])
    vv = v["valid"][pick]
    if "base" in scores:
        assert np.max(abs(scores["base"][:, :, 0, 0] - arr[:, :, 0])) < 1.0e-6
    scores["base"] = np.broadcast_to(arr[:, :, 0, None, None], (len(pick), 4, 3, 4, 7))
    scores[name] = arr[:, :, 1:].reshape(-1, 4, 3, 4, 7)
for name, values in scores.items():
    failure = values[..., [1, 2, 4, 5, 6]] < 0.999999
    ctrl[name] = dict(
        fails=failure.mean((1, 2))[vv].mean(0).tolist(),
        only_comfort=float(
            (failure[..., 3] & (failure.sum(-1) == 1)).mean((1, 2))[vv].mean()
        ),
        pass_rate=float(ok(values).mean((1, 2))[vv].mean()),
    )
print(ctrl)
(O / "components.json").write_text(json.dumps(ctrl, indent=2))
