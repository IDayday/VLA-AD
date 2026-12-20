"""Separate external-architecture check on three frozen, per-request independent banks."""
from discovery import *


def maneuver():
    folder = P1.parent / "p2"
    files = [folder / f"eval-{i}.npz" for i in (91, 137, 239)]
    a, b, c = [dict(np.load(path)) for path in files]
    for f in (a, b, c):
        assert str(f["source"]) == "ManeuverFlow"
        assert f["F"].shape == (263, 8, 16) and np.isin(f["F"], [0, 1]).all()
        np.testing.assert_array_equal(a["token"], f["token"])
        np.testing.assert_array_equal(a["log"], f["log"])
        np.testing.assert_allclose(a["pi"], f["pi"], atol=1e-6)
    logs = a["log"]
    pi = a["pi"].astype(float)
    pi /= pi.sum(1, keepdims=True)
    r = pi.argmax(1)
    y = np.zeros((263, 48, 8, 9))
    for k, j in [("PDMS", 0), ("F", 7), ("label", 8)]:
        y[..., j] = np.concatenate([f[k].transpose(0, 2, 1) for f in [a, b, c]], 1)
    res = dict(
        files=[sha(path) for path in files],
        frames=len(pi),
        logs=len(set(logs)),
        cached_calls=len(pi) * 384,
    )
    for budget in (8, 16, 32):
        rec = res[str(budget)] = {}
        data = {}
        for kind in [
            "repeat",
            "iid",
            "top3",
            "equal",
            "shuffle",
            "guided",
            "pure",
            "iid_confirm",
            "top3_confirm",
            "equal_again",
            "perm_confirm",
        ]:
            runs = [analyze(y, pi, r, budget, kind, 1119 + s) for s in range(4)]
            v = {k: np.mean([a[k] for a in runs], 0) for k in runs[0]}
            rec[kind] = summary(v, logs)
            data[kind] = v
        rec["deltas"] = {
            k: summary(change(data["guided"], v), logs)
            for k, v in data.items()
            if k != "guided"
        }
    print("MF", res["16"]["guided"]["gain_R"], res["16"]["deltas"]["top3"]["gain_R"])
    dump(ROOT / "MF-discovery.json", res)


def natural():
    out = {}
    for model in ["A", "B"]:
        path = P1 / f"curves/200/{model}-19/private.npz"
        x = np.load(path)
        idx = (x["fold"] == 2) & (x["turn"] == 0)
        assert idx.sum() == 256
        g = GROUP[x["row"][idx]]
        s = x["score"][idx, 17:81, 0]
        f = x["F"][idx, 17:81]
        r = f * s
        out[model] = {
            str(k): ci(
                dict(
                    pool=r[:, :k].max(1),
                    R=r[:, :k],
                    F=f[:, :k],
                    S=s[:, :k],
                    first=(r[:, :k] >= 0.90).any(1),
                ),
                g,
            )
            for k in [8, 16, 32]
        }
        out[model]["sha"] = sha(path)
    dump(ROOT / "natural.json", out)


if __name__ == "__main__":
    natural()
    maneuver()
