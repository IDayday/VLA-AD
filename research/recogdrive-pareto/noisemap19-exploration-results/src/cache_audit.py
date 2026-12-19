from protocol import *
import relabel, grouping, opportunity


def labels(z):
    a = z["official"][:, 64:128]
    f = ok(a)
    s = f & z["same"][:, 64:128]
    y = z["y"][:, 64:128]
    u = (y - z["goal"][:, 0, None]) / np.diff(z["goal"], axis=1)
    return np.select(
        [~f, s & (u >= 0) & (u <= 1 / 3), s & (u >= 2 / 3) & (u <= 1)],
        ["FAIL", "S", "L"],
        "OTHER",
    )


modes = ["iid", "mix", "separate", "placebo", "matched"]


def permute(l, s, i):
    seed = key("permute", i)
    iid = grouping.assign(l, "iid", seed)
    low, high = grouping.limits(l)
    if low == high:
        return np.repeat(iid[None], 5, axis=0)
    out = [grouping.assign(l, k, seed) for k in modes[:4]]
    # Preserve exact failure count and passing score quartile counts per group.
    q = np.digitize(s, np.quantile(s, [0.25, 0.5, 0.75]))
    q[l == "FAIL"] = 4
    g = np.random.default_rng(seed)
    best = iid
    v = grouping.dual(l, best)
    for _ in range(128):
        p = iid.copy()
        for k in range(5):
            mask = q[iid] == k
            p[mask] = g.permutation(p[mask])
        h = grouping.dual(l, p)
        if h > v:
            best = p
            v = h
    out.append(best)
    return np.stack(out)


if __name__ == "__main__":
    rows = []
    index = []
    for m in ["IL", "C2"]:
        z = relabel.load(old / "checked", m)
        for stream, j in relabel.STREAMS.items():
            r = slice(j, j + 64)
            data = {}
            for k, s, l, v in relabel.event_masks(z):
                data["both_" + k] = (
                    s[:, r].reshape(-1, 4, 16).any(2)
                    & l[:, r].reshape(-1, 4, 16).any(2)
                ).mean(1)
            for b in [1, 2, 3, 5]:
                labels0 = np.digitize(
                    (z["y"] - z["goal"][:, 0, None]) / np.diff(z["goal"], axis=1),
                    np.arange(1, b) / b,
                )
                vals = []
                for i, x in enumerate(rich):
                    use = z["same"][i, r] & ok(z["official"][i, r])
                    p = np.arange(64)[use] < 16
                    vals.append(
                        opportunity.empirical_gap(
                            labels0[i, r][use], z["official"][i, r, 0][use], p
                        )
                        if p.any()
                        else [np.nan, np.nan]
                    )
                data[f"missing_{b}"], data[f"within_{b}"] = np.array(vals).T
            for k, x in data.items():
                for f, sl in [
                    ("all", slice(None)),
                    ("pilot", slice(32)),
                    ("cal", slice(32, 64)),
                    ("eval", slice(64, None)),
                ]:
                    rows.append(
                        dict(
                            model=m,
                            stream=stream,
                            fold=f,
                            metric=k,
                            **stats(rich[sl], x[sl]),
                        )
                    )
        if m == "C2":
            lab = labels(z)
            for i, l in enumerate(lab):
                p = permute(l, z["official"][i, 64:128, 0], i)
                assert all(np.array_equal(np.sort(h.ravel()), np.arange(64)) for h in p)
                index.append(p)
            index = np.stack(index)
            manipulable = np.array([a != b for a, b in map(grouping.limits, lab)])
            print("manipulable", manipulable.sum())
            np.savez(W / "perms.npz", p=index, lab=lab, manip=manipulable)
            groups = []
            for k, n in enumerate(modes):
                values = np.array([grouping.dual(l, p[k]) for l, p in zip(lab, index)])
                for layer, mask in [
                    ("all", np.ones(128, bool)),
                    ("change", manipulable),
                ]:
                    groups.append(
                        dict(
                            mode=n,
                            layer=layer,
                            nframes=mask.sum(),
                            groups=mask.sum() * 4,
                            both=values[mask].sum(),
                        )
                    )
            csvwrite(out / "grouping.csv", groups)
    csvwrite(out / "cache_logs.csv", rows)
