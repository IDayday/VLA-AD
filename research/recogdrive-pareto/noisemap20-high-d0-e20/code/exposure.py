"""Read the two existing D0-19 schedules up to a given training checkpoint."""
from pathlib import Path
import argparse, hashlib, os
import numpy as np
from primary import save, read, root
from comparison import qroot


def examine(epoch):
    high = Path(os.environ["HIGH"])

    def data(r, k):
        return np.load(r / (k + ".npy"), mmap_mode="r")

    base = root / "design"
    split = data(base, "split")
    label = data(base, "label")
    full = data(base, "select19")
    meta = read(qroot / "table/manifest.json")
    retain = data(high, "keep_full")
    ptr = data(Path(os.environ["NAV8"]), "offset")
    use = data(qroot / "table", "select")
    shifted = data(qroot / "table", "row")
    high_classes = data(qroot / "table", "support")
    classes = data(base, "support")
    source = np.flatnonzero(split == 0)
    assert len(source) == 85109
    valid = high_classes[source].any(-1)
    score = data(high.parent, "v1")
    assert not np.any(high_classes & ~classes)
    assert np.all(high_classes[shifted[:epoch]].any(-1))

    def sha(x):
        return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

    for a, k in [(full, "original"), (use, "high")]:
        assert sha(a) == meta[k]["indices"]
    assert sha(shifted) == meta["table"] and sha(high_classes) == meta["support"]
    for m, d in [(source, full[:epoch]), (shifted[:epoch], use[:epoch])]:
        assert np.all((ptr[m] <= d) & (ptr[m + 1] > d)) and not np.any(split[m])
    assert np.all(retain[use[:epoch]])
    assert np.all(shifted[:epoch, valid] == source[valid]) and np.all(
        shifted[:epoch, ~valid] != source[~valid]
    )

    def describe(idx):
        counts = np.bincount(idx.ravel(), minlength=len(label))
        ids = np.flatnonzero(counts)
        y = label[ids]
        m = score[ids].astype(float)
        good = (m[:, [1, 2, 4, 5, 6]] >= 0.999999).all(1)
        pdms = m[:, 0]
        prog = m[:, 3]

        def brief(mask):
            repeats = counts[ids[mask]]

            def summ(v):
                return float(np.average(v[mask], weights=repeats))

            return dict(
                slots=int(repeats.sum()),
                unique=int(mask.sum()),
                PDMS=summ(pdms),
                progress=summ(prog),
                F=summ(good),
                good80=summ(good & (pdms >= 0.8)),
                good90=summ(good & (pdms >= 0.9)),
            )

        return dict(
            all=brief(y >= 0), by_class={str(i): brief(y == i) for i in range(8)}
        )

    w = classes[source]
    h = high_classes[source]
    paired = np.bincount(
        (label[full[:epoch, valid]] * 8 + label[use[:epoch, valid]]).ravel(),
        minlength=64,
    ).reshape(8, 8)
    summary = dict(
        epoch=epoch,
        slots=int(len(source) * epoch),
        steps=665 * epoch,
        full_pairs=int(w.sum()),
        high_pairs=int(h.sum()),
        full_counts=w.sum(0).tolist(),
        high_counts=h.sum(0).tolist(),
        train=len(source),
        retained=int(valid.sum()),
        substituted=int((~valid).sum()) * epoch,
        same_class_shared=int(paired.trace()),
        same_plan_shared=int((full[:epoch, valid] == use[:epoch, valid]).sum()),
        common_transition=paired.tolist(),
        original=describe(full[:epoch]),
        high=describe(use[:epoch]),
    )
    assert paired.sum() == valid.sum() * epoch
    assert summary["high"]["all"]["F"] == 1.0
    return summary


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("epoch", type=int)
    arg.add_argument("out", type=Path)
    opts = arg.parse_args()
    opts.out.mkdir(exist_ok=True, parents=True)
    r = examine(opts.epoch)
    save(opts.out, "exposure", r)
    print(
        r["epoch"],
        r["original"]["all"],
        r["high"]["all"],
        r["full_pairs"],
        r["high_pairs"],
        r["same_class_shared"],
    )
