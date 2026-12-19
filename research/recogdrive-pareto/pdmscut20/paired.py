"""Paired offline comparisons over exactly the same source frames. No missing-frame imputation."""

from ground_truth import *
from high import HighBank
from weights import balanced
from build import dist


def paired():
    high = HighBank(split="navtrain_all")
    ds = NavTrain8(split="navtrain_all")
    s = np.load(W / "v1.npy", mmap_mode="r")
    q = s[:, 0].astype(float) * 100
    gt = np.load(W / "gt.npz")["gt"][:, 0] * 100
    row = np.repeat(np.arange(N, dtype="i4"), np.diff(ds.array("offset")))
    label = table("label")
    support = high.array("keep_full")
    ix = high.array("source_id")
    mask = np.diff(high.array("offset")) > 0
    main = np.zeros(len(q), bool)
    main[ix] = high.array("main")
    a = balanced(row, label, np.ones(len(q), bool), N)
    w0 = balanced(row, label, main, N)
    w1 = balanced(row, label, support, N)
    w = dist(row, label, main, support, N)
    assert np.allclose(w[ix], high.array("w_execution"), atol=1.0e-7)

    def expect(w):
        return np.bincount(row, weights=w * q, minlength=N)

    orig = expect(a)
    anchor = expect(w0)
    multi = expect(w1)
    mix = expect(w)
    out = {}
    for name, sel in [
        ("all", mask),
        ("train", mask & (table("split") == 0)),
        ("val", mask & (table("split") == 1)),
    ]:
        gap = mix[sel] - gt[sel]
        out[name] = dict(
            frames=int(sel.sum()),
            gt=float(gt[sel].mean()),
            current=float(orig[sel].mean()),
            main=float(anchor[sel].mean()),
            within=float(multi[sel].mean()),
            mix=float(mix[sel].mean()),
            delta_gt=float(gap.mean()),
            mix_gt_higher=int((gap > 1.0e-4).sum()),
            mix_gt_lower=int((gap < -1.0e-4).sum()),
            mix_gt_equal=int((abs(gap) <= 1.0e-4).sum()),
        )
    out["map_coverage_pct"] = (
        100
        * np.array(high.info["profiles"]["mixture"]["map_coverage"])
        / np.array(high.info["profiles"]["current"]["map_coverage"])
    ).tolist()
    out["retained_percent"] = 100 * len(ix) / len(q)
    out["original_excluded_frame_gt"] = float(gt[~mask].mean())
    out["eligible_80_85"] = int(((q < 85) & support).sum())
    out["minimum"] = float(q[ix].min())
    out["maximum"] = float(q[ix].max())
    assert abs(out["all"]["mix"] - high.info["profiles"]["mixture"]["balanced_mean"]) < 1.0e-6
    (HERE / "paired.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(out)


if __name__ == "__main__":
    paired()
