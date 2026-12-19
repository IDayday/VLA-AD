"""Measure PDMS, scene, plan and class coverage at fixed draw budgets. None of these are model metrics."""

from ground_truth import *
from replay_sample import indices, SEED, SAMPLE
from weights import balanced, options, five
from dataset import NAMES


def read():
    ds = NavTrain8(split="navtrain_all")
    ids = indices()
    off = ds.array("offset")
    files = sorted((W / "replay").glob("*.npz"))
    frames = []
    y = []
    ref = []
    for f in files:
        with np.load(io.BytesIO(raw(f))) as z:
            frames.append(z["frame"])
            y.append(z["score"])
            ref.append(z["gt"])
            assert np.diff(off)[z["frame"]].sum() == len(z["score"])
    frames = np.concatenate(frames)
    assert len(np.unique(frames)) == len(frames) and np.isin(frames, ids).all()
    score = np.vstack(y)
    gt = np.vstack(ref)
    g = np.load(W / "gt.npz")["gt"][frames]
    ref_err = np.max(np.abs(gt - g), axis=0)
    verify(score)
    verify(gt)
    ix = np.concatenate([np.arange(off[i], off[i + 1]) for i in frames])
    row = np.repeat(np.arange(len(frames)), np.diff(off)[frames])
    assert len(ix) == len(row) == len(score)
    aux = ds.array("aux")[ix]
    with np.load(ds.root / "details.npz") as z:
        rechecked = z["score"][aux[aux >= 0]][:, [6, 0, 1, 2, 3, 4, 5]]
    axerr = np.max(abs(rechecked - score[aux >= 0]), axis=0)
    print("max paired GT delta", ref_err, "aux", axerr)
    assert ref_err.max() < 1e-6 and axerr.max() < 1e-6
    return dict(
        frame=frames,
        ref=gt,
        score=score,
        row=row,
        cls=table("label")[ix].astype(int),
        mapid=ds.array("intent")[ix].astype(int),
        motion=ds.array("motion")[ix],
        kind=ds.array("kind")[ix],
        group=table("group")[frames],
        split=table("split")[frames],
    ), dict(gt_delta=ref_err.tolist(), supplement_delta=axerr.tolist(), supplements=int((aux >= 0).sum()))


def summarize(a, subset):
    frame = a["frame"][subset]
    n = len(frame)
    sel = subset[a["row"]]
    row = np.cumsum(subset)[a["row"][sel]] - 1
    gt = a["ref"][subset]
    score = a["score"][sel]
    p = score[:, 0] * 100
    cls = a["cls"][sel]
    mapid = a["mapid"][sel]
    motion = a["motion"][sel]
    valid = five(score) & motion
    best = np.zeros(n)
    np.maximum.at(best, row, p)
    truth = gt[:, 0] * 100
    quality = dict(
        trajectory_n=len(p),
        frames=n,
        logs=int(len(np.unique(a["group"][subset]))),
        gt=float(np.mean(truth)),
        global_candidate=float(p.mean()),
        best=float(np.mean(best)),
        quantiles=np.percentile(p, [0, 1, 5, 10, 25, 50, 75, 90, 100]).tolist(),
        pass_5_motion=int(valid.sum()),
        fails_by_component=(score[:, [1, 2, 4, 5, 6]] < 0.999999).sum(0).tolist(),
        low80=int((p < 80).sum()),
        low80_five=int(((p < 80) & valid).sum()),
        high95_fail=int(((p >= 95) & ~valid).sum()),
        low85=int((p < 85).sum()),
        low85_five=int(((p < 85) & valid).sum()),
        profiles={},
    )

    def stats(k, w):
        mask = w > 0
        nr = np.bincount(row[mask], minlength=n)
        val = np.bincount(row, weights=w * p, minlength=n)
        support = np.bincount(row[mask] * 8 + cls[mask], minlength=8 * n).reshape(n, 8) > 0
        map_support = np.bincount(row[mask] * 8 + mapid[mask], minlength=8 * n).reshape(n, 8) > 0
        full = nr > 0
        assert np.allclose(np.bincount(row, weights=w, minlength=n), full)
        h = np.bincount(cls, weights=w, minlength=8) / w.sum()
        result = dict(
            plans=int(mask.sum()),
            covered=int(full.sum()),
            two_plans=int((nr >= 2).sum()),
            multi=int((support.sum(1) >= 2).sum()),
            map_multi=int((map_support.sum(1) >= 2).sum()),
            labels=support.sum(0).tolist(),
            map_labels=map_support.sum(0).tolist(),
            sample_class_percent=(h * 100).tolist(),
            mean=float(val[full].mean()),
            matched_gt=float(truth[full].mean()),
            with_gt_for_empty=float(np.where(full, val, truth).mean()),
            mass_under80=100 * float(w[p < 80].sum() / w.sum()),
            mass_under85=100 * float(w[p < 85].sum() / w.sum()),
            fail_mass=100 * float(w[~valid].sum() / w.sum()),
            components=(100 * (w @ score) / w.sum()).tolist(),
        )
        quality["profiles"][k] = result
        return val

    all_mask = np.ones(len(row), bool)

    def base(mask):
        return balanced(row, cls, mask, n)

    stats("plan_uniform", 1 / np.bincount(row)[row])
    before = stats("current", base(all_mask))
    stats("five", base(valid))
    for t in [70, 75, 80, 85, 88, 90, 92, 95, 98]:
        stats(str(t), base(p >= t))
        stats("five_" + str(t), base(valid & (p >= t)))
    for floor in [0, 80, 85, 90]:
        core, aux, mix = options(row, cls, score, motion, n, floor=floor)
        stats("primary_" + str(floor), core)
        stats("within_" + str(floor), aux)
        m = stats("mix_" + str(floor), mix)
        if floor in [80, 85]:
            covered = np.bincount(row[mix > 0], minlength=n) > 0
            quality["profiles"]["mix_" + str(floor)]["paired_gain"] = float((m - before)[covered].mean())
    return quality


if __name__ == "__main__":
    a, err = read()
    done = len(a["frame"]) == SAMPLE
    if done:
        assert np.array_equal(a["frame"], indices())
    result = dict(
        seed=SEED,
        complete=done,
        labels=list(NAMES),
        truth=json.loads((W / "truth.json").read_text()),
        check=err,
    )
    result["all"] = summarize(a, np.ones(len(a["frame"]), bool))
    result["train"] = summarize(a, a["split"] == 0)
    target = HERE / "summary.json" if done else W / "partial.json"
    target.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print("complete", done, len(a["frame"]), len(a["row"]))
    aa = result["all"]
    print({k: v for k, v in aa.items() if k != "profiles"})
    for k in [
        "current",
        "five",
        "75",
        "80",
        "85",
        "90",
        "95",
        "five_85",
        "five_90",
        "primary_80",
        "within_80",
        "mix_80",
        "mix_85",
        "mix_90",
    ]:
        c = aa["profiles"][k]
        print(
            k,
            c["plans"],
            c["covered"],
            c["multi"],
            round(c["mean"], 2),
            round(c["with_gt_for_empty"], 2),
            round(c["mass_under85"], 1),
            round(c["fail_mass"], 2),
        )
