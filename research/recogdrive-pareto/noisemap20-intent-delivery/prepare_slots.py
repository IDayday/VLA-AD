"""Build paired training selections without changing the original data or model."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ARMS = ("G0", "G1", "G2", "G3a", "G3b")
HERE = Path(__file__).resolve().parent


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def valid(score):
    return (score[..., [1, 2, 4, 5, 6]] >= .999999).all(-1)


def schedule(old, source, ptr, label, score, seed=20261220):
    """old shape is (epochs, training frames); indices into full plan bank."""
    assert old.ndim == 2 and len(source) == old.shape[1] == len(np.unique(source))
    assert np.issubdtype(old.dtype, np.integer)
    assert len(label) == len(score) == ptr[-1] and score.shape[1] >= 7
    assert (np.diff(ptr) >= 0).all() and ptr[0] == 0
    assert ((old >= ptr[source]) & (old < ptr[source+1])).all()
    rng = np.random.default_rng(seed)
    mask = rng.random(old.shape) < .25
    rank = rng.random(old.shape)
    out = {k: old.copy() for k in ARMS}
    eligible = np.zeros_like(mask)
    repeat = np.zeros_like(mask)
    for col, scene in enumerate(source):
        lo, hi = int(ptr[scene]), int(ptr[scene+1])
        ids = np.arange(lo, hi)
        y = label[lo:hi]
        v = score[lo:hi, :7]
        assert np.isin(y, np.arange(8)).all() and np.isfinite(v).all()
        passed = valid(v)
        high = passed & (v[:, 0] >= .8)
        low = passed & ~high
        idx = old[:, col] - lo
        classes = y[idx]
        duplicate = np.ones(len(idx), bool)
        duplicate[np.unique(idx, return_index=True)[1]] = False
        for z in np.unique(classes):
            if z == 0:  # never accelerate the stop/low-speed request in this pilot
                continue
            in_class = y == z
            pool = ids[in_class & passed]
            if not len(pool):
                continue
            progress = v[pool-lo, 3]
            cutoff = np.sort(progress)[-((len(pool)+3)//4)]
            upper = pool[progress >= cutoff]
            take = (classes == z) & mask[:, col]
            if len(pool) == 1 or progress.min() < progress.max():
                for arm, choices in (("G1", pool), ("G2", upper)):
                    q = (rank[take, col]*len(choices)).astype(int)
                    out[arm][take, col] = choices[q]
            # A second, separately paired test. Only change *repeat* low slots
            # when an observed same-class high plan exists. Retain all originals.
            better = ids[in_class & high]
            if len(better):
                eligible[:, col] |= (classes == z) & low[idx]
                choose = (classes == z) & low[idx] & duplicate
                repeat[:, col] |= choose
                for arm, choices in (("G3a", pool), ("G3b", better)):
                    q = (rank[choose, col]*len(choices)).astype(int)
                    out[arm][choose, col] = choices[q]
    details = {}
    before = score[old, :7]
    w0 = valid(before)
    good0 = w0 & (before[..., 0] >= .8)
    cls = label[old]
    for arm, arr in out.items():
        assert ((arr >= ptr[source]) & (arr < ptr[source+1])).all()
        np.testing.assert_array_equal(label[arr], cls)
        active = arr != old
        s = score[arr, :7]
        w = valid(s)
        good = w & (s[..., 0] >= .8)
        assert not (active & ((cls == 0) | ~w)).any()
        lost = len(np.setdiff1d(old, arr))
        if arm in ("G1", "G2"):
            assert not (active & ~mask).any()
        if arm.startswith("G3"):
            assert not (active & ~repeat).any() and lost == 0
            assert not (good0 & ~good).any()
        if arm == "G3b":
            np.testing.assert_array_equal(active, repeat)
            assert good[active].all()
        details[arm] = dict(window_array_sha=digest(arr), changed=int(active.sum()),
                            dropped_unique_ids=lost, unique_ids=len(np.unique(arr)),
                            F=float(w.mean()), PDMS=float(s[..., 0].mean()),
                            FP=float((w*s[..., 3]).mean()), high80=int(good.sum()),
                            lost_high80=int((good0 & ~good).sum()),
                            changed_by_class=np.bincount(cls[active].astype(int),
                                                         minlength=8).tolist())
    counts = dict(slots=old.size, seed=seed, eligible_low=int(eligible.sum()),
                  eligible_repeat_low=int(repeat.sum()),
                  G2_vs_G1_different=int((out["G2"] != out["G1"]).sum()),
                  G3b_vs_G3a_different=int((out["G3b"] != out["G3a"]).sum()),
                  arms=details)
    return out, counts


def prepare(p1, nav8, v1, dest):
    def load(path):
        return np.load(path, mmap_mode="r", allow_pickle=False)
    d = p1 / "design"
    table = load(d / "select19.npy")
    approved = json.loads((HERE.parent / "noisemap19-sft-results/exposure.json").read_text())
    src = np.flatnonzero(load(d / "split.npy") == 0)
    assert table.shape == (200, 85109) and len(src) == table.shape[1]
    base = digest(table)
    assert base == approved["seeds"]["19"]["indices"]
    ptr = load(nav8 / "offset.npy").astype(np.int64)
    label = load(d / "label.npy")
    score = load(v1)
    original = json.loads((HERE.parent / "noisemap20-stage1/high-50/exposure.json").read_text())
    # Verify training-bank alignment against a prior run before touching the new table.
    ref = original["original"]["all"]
    m = score[table[:50], :7].astype(float)
    f = valid(m)
    for key, val in (("F", f), ("good80", f & (m[..., 0] >= .8)),
                     ("PDMS", m[..., 0]), ("progress", m[..., 3])):
        np.testing.assert_allclose(val.mean(), ref[key], rtol=0, atol=1e-7)
    del m, f
    out, report = schedule(table[50:60], src, ptr, label, score)
    report.update(original_sha=base, window_one_based=[51, 60], train_rows=len(src))
    dest.mkdir(parents=True, exist_ok=False)
    for name, arr in out.items():
        new = table.copy()
        new[50:60] = arr
        report["arms"][name]["indices"] = digest(new)
        np.save(dest / (name+".npy"), new, allow_pickle=False)
    assert report["arms"]["G0"]["indices"] == base
    with (dest / "manifest.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("p1", "nav8", "v1", "dest"):
        p.add_argument(arg, type=Path)
    prepare(**vars(p.parse_args()))
