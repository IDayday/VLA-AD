"""Compare negative pairing, label dropout, and single-supervision controls on aligned rows."""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
from primary import (
    read,
    raw,
    root,
    path,
    group,
    witness,
    train,
    frame_data,
    save,
    per_log,
    intervals,
    delta,
)

ARMS = ["A", "B", "C", "D0", "neg", "D10"]


def assignments(epoch):
    base = root / "design"

    def load(name):
        return np.load(base / (name + ".npy"), mmap_mode="r")

    rows = np.flatnonzero(load("split") == 0)
    sel = load("select19")
    lab = load("label")
    neg = load("negative19")
    drop = load("drop19")
    assert len(rows) == 85109 and sel.shape == neg.shape == drop.shape == (
        200,
        len(rows),
    )
    m = witness[rows].sum(-1)
    assert min(m) > 0
    counts = []
    for start in range(0, len(rows), 4096):
        sl = slice(start, start + 4096)
        z = lab[sel[:, sl]]
        assert np.array_equal(np.sort(z, axis=0), np.sort(neg[:, sl], axis=0))
        assert np.all(witness[rows[sl]][np.arange(z.shape[1]), neg[:, sl]])
    original = lab[sel[:epoch]]
    shuffled = neg[:epoch]
    for mask in [m > 0, m == 1, m >= 2]:
        a, b = original[:, mask], shuffled[:, mask]
        counts.append(
            dict(
                frames=int(mask.sum()),
                slots=int(a.size),
                different=int(np.sum(a != b)),
                dropped=int(drop[:epoch, mask].sum()),
                confusion=np.bincount((a * 8 + b).ravel(), minlength=64)
                .reshape(8, 8)
                .tolist(),
            )
        )
    return dict(
        full_scene_counts_verified=200, all=counts[0], single=counts[1], multi=counts[2]
    )


def full_table(epoch, turn):
    data = {}
    first = None
    for label in ARMS + ["B37", "IL"]:
        loc = (
            root / "mini-control/IL"
            if label == "IL"
            else path("B", 37, epoch)
            if label == "B37"
            else path(label, 19, epoch)
        )
        ids, v = per_log(loc, turn)
        if first is None:
            first = ids
        np.testing.assert_array_equal(first, ids)
        d = raw(loc)
        v.update(frame_data(d, turn))
        data[label] = v
    for a, b in [
        ("D0", "neg"),
        ("D10", "D0"),
        ("D10", "B"),
        ("D0", "B"),
        ("C", "A"),
        ("B", "A"),
        ("D0", "C"),
        ("D0", "IL"),
        ("B", "IL"),
        ("A", "IL"),
        ("B37", "B"),
    ]:
        data[a + "-" + b] = delta(data[a], data[b])
    difference = delta(data["D0-B"], data["C-A"])
    data["interaction"] = {
        k: v
        for k, v in difference.items()
        if k.startswith("0-") or k in ["PDMS", "F", "progress", "R", "NC", "DAC"]
    }
    return {name: intervals(x) for name, x in data.items()}


def main(out, epoch):
    out.mkdir(exist_ok=True, parents=True)
    runs = ARMS + ["B37"]
    holdout = {}
    sensitivity = {}
    for a in runs:
        loc = path("B", 37, epoch) if a == "B37" else path(a, 19, epoch)
        r = read(loc / "report.json")
        if a not in ["B", "D0"]:
            save(out, a, r)
        holdout[a] = {
            f: dict(
                solo=v["solo"],
                control=v["control"]["paired"],
                coverage=v["coverage"]["0-64"],
            )
            for f, v in r.items()
        }
        sensitivity[a] = read(loc / "sensitivity.json")
    save(out, "sensitivity", sensitivity)
    save(
        out,
        "training",
        dict(
            s19=train(19, epoch, ARMS),
            s37=train(37, epoch, ["B"]),
            assignment=assignments(epoch),
        ),
    )
    save(
        out,
        "environment",
        {
            a: read(root / f"ordered/{a}.json")
            for a in ["A-19-0", "B-19-5", "D0-19-5", f"B-19-{epoch}", f"D0-19-{epoch}"]
        },
    )
    guidance = read(root / f"guide{epoch}/guidance.json")
    save(out, "guidance", guidance)
    for j, k in enumerate(["natural", "turn"]):
        t = full_table(epoch, j)
        # Split by observed levels and aligned differences to keep files reviewable.
        save(
            out, k + "-levels", {key: v for key, v in t.items() if key in runs + ["IL"]}
        )
        save(
            out,
            k + "-paired",
            {key: v for key, v in t.items() if key not in runs + ["IL"]},
        )
    save(out, "summary", holdout)
    print("OK", epoch, sorted(holdout), guidance["parity"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--epoch", type=int, default=20)
    opt = parser.parse_args()
    main(opt.out, opt.epoch)
