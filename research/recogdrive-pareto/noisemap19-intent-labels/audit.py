"""Fail closed on bank/score/split mismatch. Publish only aggregate counts and digests."""
from catalog import *
from dataset import SPLITS, CONTINUOUS
from labels import cache8, references
import concurrent.futures as cf


def get(k):
    return np.load(W / (k + ".npy"), mmap_mode="r")


def check(i):
    p = W / "execution" / f"{i:06d}.npz"
    with np.load(p) as f:
        ctx = dict(f)
    g = ctx["group"]
    a, b = ref[0][i], ref[0][min(i + 128, N)]
    assert (
        np.array_equal(ref[1][a:b], g)
        and np.array_equal(ref[2][a:b], ctx["source"])
        and np.array_equal(ref[3][a:b], ctx["slot"])
    )
    assert np.array_equal(track[g], mf.classify(ctx["track"]))
    assert np.array_equal(passed[g], cache8._passed(ctx["score"]))
    assert np.array_equal(ctx["continuous"], motion(ctx["track"]))
    assert not np.any(ctx["kept"] & ~ctx["eligible"])
    assert np.array_equal(
        ctx["eligible"], (ctx["source"] < 2) & ctx["F"] & (mask[g] == 0)
    )
    count = 0
    err = 0.0
    frames = 0
    changes = 0
    for j, (l, h) in enumerate(zip(ctx["offset"][:-1], ctx["offset"][1:])):
        k = i + j
        if k not in pilot:
            continue
        ix = np.arange(l, h)
        ix = ix[np.isin(ctx["source"][ix], [0, 1, 5])]
        with np.load(Path(os.environ["LAST"]) / "roads" / f"{k}.npz") as d:
            assert np.array_equal(d["p"], plan[g[ix]])
            assert np.array_equal(
                d["source"], np.where(ctx["source"][ix] == 5, 2, ctx["source"][ix])
            )
            tr = cache8._relative(d["x"][:, 5::5], d["x"][-1, 0])
            err = max(err, float(np.abs(tr - ctx["track"][ix]).max()))
            changes += int(
                (mf.classify(tr) != ctx["executed"][ix]).sum()
                + (d["F"] != ctx["F"][ix]).sum()
            )
            count += len(ix)
            frames += 1
    return (
        digest(p),
        np.stack(
            [
                np.bincount(ctx["source"][s], minlength=6)
                for s in [np.ones(len(g), bool), ctx["F"], ctx["eligible"], ctx["kept"]]
            ]
        ),
        count,
        frames,
        err,
        changes,
    )


def stats(k, classes, split=4):
    r = row[k]
    y = classes[k]
    f = np.ones(N, bool) if split == 4 else folds == split
    if split != 4:
        s = f[r]
        y = y[s]
        r = r[s]
    has = np.zeros((N, 8), bool)
    good = y >= 0
    has[r[good], y[good]] = True
    hist = np.bincount(has[f].sum(1), minlength=9)
    return dict(
        records=len(y),
        labels=int(good.sum()),
        classes=np.bincount(y[good], minlength=8).tolist(),
        class_frames=has.sum(0).tolist(),
        frames_with_label=int(hist[1:].sum()),
        multi=int(hist[2:].sum()),
        hist=hist.tolist(),
    )


def main():
    global ref, pilot, track, passed, mask, plan, row, folds
    ref = references()
    sample = read(Path(os.environ["PILOT82"]) / "samples.json")
    pilot = set(r["idx"] for k in ("natural", "turn") for r in sample[k])
    assert len(pilot) == 1250
    (
        row,
        plan,
        folds,
        mask,
        track,
        passed,
        selected,
        primary,
        v2,
        tier,
        shape,
        src,
        official,
        logid,
    ) = [
        get(k)
        for k in (
            "row",
            "plan",
            "split",
            "mask",
            "tracked",
            "passed",
            "selected",
            "primary",
            "v2",
            "tier",
            "shape",
            "sources",
            "official",
            "logid",
        )
    ]
    with cf.ThreadPoolExecutor(6) as pool:
        checks = list(pool.map(check, range(0, N, 128)))
    z = read(W / "run.json")
    z.update(
        references=np.sum([q[1] for q in checks], axis=0).tolist(),
        pilot_records=sum(q[2] for q in checks),
        pilot_frames=sum(q[3] for q in checks),
        pilot_max_error=max(q[4] for q in checks),
        pilot_changes=sum(q[5] for q in checks),
    )
    print(z, flush=True)
    assert (
        z["pilot_frames"] == 1250
        and not z["pilot_changes"]
        and z["pilot_max_error"] < 1e-5
    )
    assert z["prior_max_error"] < 1e-5
    assert z["references"][0] == [552320, 1037290, 132284, 418555, 348712, 103288]
    assert (shape >= 0).all() and (shape < 8).all()
    assert ((selected < 0) | ((passed == 1) & (selected == track) & (mask == 0))).all()
    assert ((primary < 0) | ((tier & 1 > 0) & (primary == v2) & (mask == 0))).all()
    assert np.all((official & mask) == official)
    for k in ORDER:
        assert np.array_equal(get(k + ".ids"), ids(k))
    assert np.array_equal(track[ids("v1")], tab("v1")[:, 4])
    assert np.all(passed[ids("v1")] == 1)
    v = ids("sta")
    assert np.array_equal(get("sta.slot"), tab("sta")[:, 1]) and np.array_equal(
        shape[v], tab("sta")[:, 3]
    )
    assert (np.diff(row[get("group")]) >= 0).all()
    assert np.array_equal(np.diff(get("offset")), np.bincount(row, minlength=N))
    assert (
        len(np.unique(logid))
        == sum(len(np.unique(logid[folds == i])) for i in range(4))
        == 162
    )
    allv = tier > 0
    off = official != 0
    assert not (off & ((selected >= 0) | (primary >= 0))).any()
    profile = dict()
    for name, k in [
        ("v2", allv),
        ("bank", (src & 32) > 0),
        ("targets32", v),
        ("catalog", slice(None)),
    ]:
        profile[name] = dict(
            total=len(mask[k]),
            documented=int(off[k].sum()),
            flagged=int((mask[k] != 0).sum()),
            bits=[int(np.count_nonzero(mask[k] & (1 << b))) for b in range(8)],
        )
    z.update(
        prior_records=len(ids("v1")),
        shape_disagree=int(((track != shape) & (track >= 0)).sum()),
        executed_distinct=int((track >= 0).sum()),
    )
    print(profile, flush=True)
    public = dict(
        schema="navtrain-intent-8-v1",
        parent="c8412b2b9a9d54602d07864325f135ac35c1bfca",
        names=mf.NAMES,
        continuous=CONTINUOUS,
        integrity=z,
        returns=profile,
        sets={},
        folds={},
    )
    for name, y, k in [
        ("map_original", v2, allv),
        ("map_screened", np.where(mask == 0, v2, -1), allv),
        ("map_strict", primary, allv),
        ("execution", selected, (selected >= 0)),
        ("targets32_shape", shape, v),
        ("targets32_execution", selected, v),
        ("targets32_strict_map", primary, v),
        ("v2_without_references", primary, allv & (src < 64)),
    ]:
        public["sets"][name] = stats(k, y)
    for i, name in enumerate(SPLITS):
        f = folds == i
        public["folds"][name] = dict(
            frames=int(f.sum()),
            logs=len(np.unique(logid[f])),
            strict=stats(primary >= 0, primary, i),
            execution=stats(selected >= 0, selected, i),
        )
    h = {p.name: digest(p) for p in sorted(W.glob("*.npy"))}
    h.update({f"execution/{i:06d}.npz": t[0] for i, t in zip(range(0, N, 128), checks)})
    d = hashlib.sha256(json.dumps(h, sort_keys=True).encode()).hexdigest()
    public.update(private_files=len(h), private_digest=d)
    marker = W / "COMPLETE.json"
    tmp = W / "checked.tmp"
    tmp.write_text(
        json.dumps(dict(schema=public["schema"], complete=True, hashes=h, digest=d))
    )
    tmp.replace(marker)
    Path("summary.json").write_text(json.dumps(public, indent=1) + "\n")
    print("valid", len(h), d)


if __name__ == "__main__":
    assert __debug__
    main()
