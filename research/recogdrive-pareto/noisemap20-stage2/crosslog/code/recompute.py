"""Private recomputation of the 304-frame aggregate. CPU only, no fitting."""
import hashlib, itertools, json, os
from pathlib import Path
import numpy as np
import torch
from held_contrasts import policy, measure, METRICS, ARMS, SEEDS
from fit_value import Readout

root = Path(os.environ["P1"])
folder = root / "crosslog"
fit = root / "router-regression"
ref = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def weights(n):
    draws = np.array(list(itertools.product(range(n), repeat=n)))
    return np.eye(n)[draws].mean(1)


def describe(a):
    # [seed, log, metric]. Resample each axis independently with identical
    # draws for both arms. Positive/negative counts are across seed means.
    y = a.mean(0)
    data = np.einsum("slk,as,bl->abk", a, weights(len(a)), lw, optimize=True)
    lo, hi = np.quantile(data.reshape(-1, a.shape[-1]), [0.025, 0.975], axis=0)
    loo = (y.sum(0) - y) / 4
    return np.stack(
        [
            y.mean(0) * 100,
            100 * lo,
            100 * hi,
            100 * loo.min(0),
            100 * loo.max(0),
            (y > 1e-12).sum(0),
            (y < -1e-12).sum(0),
        ],
        -1,
    )


def summarize(rows, keys):
    return {
        name: dict(zip(keys, describe(a).round(6).tolist())) for name, a in rows.items()
    }


def score(a, target=None):
    s, p, f = a[..., 0], a[..., 3], a[..., 7]
    assert np.array_equal(f, (a[..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1))
    vals = [s, f, p, f * s, f * (1 - p) * 5 / 12]
    if target is not None:
        h = f * (a[..., 8] == target)
        vals.extend([h, h * s, h * p, h * (s >= 0.90)])
    return (proj.T @ np.stack(vals, -1).mean(1))[None]


def one():
    keys = ["PDMS", "F", "progress", "R", "loss_FP", "FH", "FHS", "FHP", "matched90"]
    s, c, d = {}, {}, {}
    for name in ("G50", "G0", "G1", "G2", "B", "IL"):
        src = folder / "p1" / name
        cost = read(src / "cost.json")
        assert cost["result"] == sha(src / "out.npz")
        assert cost["code"] == sha(ref / "code/cross_one.py")
        with np.load(src / "out.npz") as x:
            a = x["a"]
            np.testing.assert_array_equal(ids, x["ids"])
            if name in ("B", "IL"):
                s[name] = score(a)
                continue
            c[name] = score(a[:, :16], np.tile(np.arange(8), 2))
            for j, r in enumerate(["D0", "FullFP", "H3"]):
                s[name + "_" + r] = score(
                    a[:, 145 + j * 2 : 147 + j * 2], x["z"][:, j, None]
                )
            d["H3-FullFP_" + name] = s[name + "_H3"] - s[name + "_FullFP"]
    for a, b in [("G2", "G1"), ("G1", "G0"), ("G2", "G0")]:
        prefix = a + "-" + b + "_"
        d[prefix + "all"] = c[a] - c[b]
        for t in ["FullFP", "H3"]:
            d[prefix + t] = s[a + "_" + t] - s[b + "_" + t]
    d["selection"] = (d["H3-FullFP_G0"] + d["H3-FullFP_G2"]) / 2
    d["generation"] = (d["G2-G0_FullFP"] + d["G2-G0_H3"]) / 2
    d["interaction"] = d["H3-FullFP_G2"] - d["H3-FullFP_G0"]
    d["total"] = s["G2_H3"] - s["G0_FullFP"]
    return dict(
        P1_single=summarize(s, keys),
        P1_control=summarize(c, keys),
        P1_contrasts=summarize(d, keys),
    )


def two():
    torch.set_num_threads(1)
    train = root / "route-repeat/relative"
    with np.load(fit / "scale.npz") as a, np.load(folder / "pre-100.npz") as obs:
        np.testing.assert_array_equal(obs["ids"], ids)
        x = torch.from_numpy(((obs["x"] - a["mu"]) / a["sd"]).clip(-6, 6).astype("f"))
    r, h, d = {}, {}, {}
    for m in ("D0", "neg"):
        src = folder / "p2/extra" / m
        meta = read(src / "confirmed.json")
        assert meta["input"]["file"] == sha(src / "scored.npz")
        assert meta["raw"]["any_difference"] == 0
        assert meta["compact"]["max_abs"] < 1e-9
        assert all(
            meta["compact"][k] == 0
            for k in (
                "F_changes",
                "execution_changes",
                "pass_80_changes",
                "pass_90_changes",
            )
        )
        with np.load(src / "scored.npz") as t:
            order = np.argsort(t["idx"])
            np.testing.assert_array_equal(ids, t["idx"][order])
            if m == "D0":
                prior = t["pi"][order].astype(float)
            assert t["keys"].tolist() == [383113, 383117]
            table = measure(t, np.ones(2, bool))[order]

        def agg(p):
            return np.einsum("sfz,fzk,fl->slk", p, table, proj, optimize=True)

        ps = policy(train, m, 0, prior)[:, 0]
        pf = policy(train, m, 1600, prior)
        for mode in ("sample", "top1"):
            k = m + "_" + mode + "_"
            for i, a in enumerate(["start", *ARMS]):
                p = ps if i == 0 else pf[:, i - 1]
                if mode == "top1":
                    p = np.eye(8)[p.argmax(-1)]
                r[k + a] = agg(p)
                if i:
                    d[k + a + "-start"] = r[k + a] - r[k + "start"]
            d[k + "balanced-iid"] = r[k + "balanced"] - r[k + "iid"]
        for scope in ("full", "prob"):
            u = x.clone()
            if scope == "prob":
                u[:, :-8] = 0
            k = m + "_" + scope + "_"
            for arm in ARMS:
                choices = []
                for seed in SEEDS:
                    path = fit / "weights" / f"{scope}-{m}-{seed}-{arm}.pt"
                    receipt = read(path.with_suffix(".json"))
                    assert sha(path) == receipt["weights"]
                    pack = torch.load(path, map_location="cpu", weights_only=True)
                    assert pack["info"] == receipt["identity"]
                    net = Readout().eval()
                    net.load_state_dict(pack["state"])
                    with torch.inference_mode():
                        choices.append(net(u)[..., 0].argmax(-1).numpy())
                h[k + arm] = agg(np.eye(8)[np.stack(choices)])
                d[k + arm + "-start"] = h[k + arm] - r[m + "_top1_start"]
                d[k + arm + "-iid"] = h[k + arm] - h[k + "iid"]
    for mode in ("sample", "top1", "full", "prob"):
        end = "_" + mode + "_balanced-iid"
        d["interaction_" + mode] = d["D0" + end] - d["neg" + end]
    return dict(
        P2_router=summarize(r, METRICS),
        P2_readout=summarize(h, METRICS),
        P2_contrasts=summarize(d, METRICS),
    )


if __name__ == "__main__":
    expected = read(ref / "aggregate.json")
    ids = np.load(folder / "pre-100.npz")["ids"]
    groups = np.load(root / "design/group.npy")
    logs, ix, n = np.unique(groups[ids], return_inverse=True, return_counts=True)
    assert sorted(n) == [17, 65, 66, 69, 87] and len(set(ids)) == 304
    with np.load(fit / "context.npz") as ctx:
        assert not set(logs).intersection(groups[np.r_[ctx["ids"], ctx["tests"]]])
    proj = np.eye(5)[ix] / n
    lw = weights(5)
    for part in [one, two]:
        result = part()
        for section, rows in result.items():
            assert rows.keys() == expected[section].keys()
            for name, row in rows.items():
                assert row.keys() == expected[section][name].keys()
                for metric, est in row.items():
                    np.testing.assert_allclose(
                        est,
                        expected[section][name][metric],
                        atol=2e-5,
                        rtol=0,
                        err_msg=str((section, name, metric)),
                    )
            print("PASS", section, len(rows), flush=True)
