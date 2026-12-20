"""Vary class and trajectory source on the same eligible training frames only."""

import argparse
import json
from pathlib import Path
import numpy as np
from prepare import DES, NAV, EPOCHS, digest, sha

GROUPS = ("bank", "same")


def rows_for(labels, cls, draw):
    match = labels == cls[None, :]
    counts = match.sum(0)
    which = (draw * np.maximum(1, counts)).astype(int)
    # Select the occurrence by order. Repeated uses in the original 50 epochs count repeatedly.
    return np.stack(
        [np.argmax(np.cumsum(match, axis=0) > k[None], axis=0) for k in which]
    )


def run(root):
    info = json.loads((root / "teacher.json").read_bytes())
    assert sha(root / "teacher.npz") == info["file"]
    with np.load(root / "teacher.npz") as f:
        data = dict(f)
    assert {k: digest(a) for k, a in data.items()} == info["fingerprint"]
    ids, preferred = data["ids"], data["z"]
    train = np.flatnonzero(np.load(DES / "split.npy") == 0)
    j = np.searchsorted(train, ids)
    np.testing.assert_array_equal(train[j], ids)
    old = np.load(DES / "select19.npy", mmap_mode="r")[:50, j]
    labels = np.load(DES / "label.npy", mmap_mode="r")[old]
    seen = (labels == preferred).any(0)
    np.testing.assert_array_equal(
        seen, np.load(DES / "support.npy", mmap_mode="r")[ids, preferred]
    )
    assert seen.sum() == 5861 and len(ids) == 6642
    rng = np.random.default_rng(533623)
    n = len(ids)
    idx = np.arange(n)
    sampled = labels[rng.integers(len(old), size=n), idx].astype(preferred.dtype)
    sampled = np.where(seen, sampled, preferred)
    draw = rng.random((EPOCHS, n))
    same = sampled == preferred
    meta = dict(
        exposures=EPOCHS * 2 * n,
        eligible=int(seen.sum()),
        common=int((~seen).sum()),
        different=int((~same).sum()),
        fraction=float((~same).sum() / seen.sum()),
        teacher=info["file"],
        protocol=sha(Path(__file__).with_name("library.md")),
        code=sha(Path(__file__)),
        arms={},
    )
    plans = np.load(NAV / "plan.npy", mmap_mode="r")
    cases = {}
    for arm, z in zip(GROUPS, (sampled, preferred)):
        choice = rows_for(labels, z, draw)
        np.testing.assert_array_equal(
            labels[choice, idx][:, seen], np.tile(z[seen], (EPOCHS, 1))
        )
        source = old[choice, idx]
        y = data["y"].copy()
        y[:, seen] = plans[source[:, seen]]
        assert np.isfinite(y).all()
        np.testing.assert_array_equal(y[:, ~seen], data["y"][:, ~seen])
        updated = dict(data, z=z.copy(), y=y)
        cases[arm] = updated
        out = root / "library" / arm
        out.mkdir(exist_ok=True, parents=True)
        file = out / "teacher.npz"
        if not file.exists():
            np.savez(file, **updated)
        with np.load(file) as f:
            for k, v in updated.items():
                np.testing.assert_array_equal(v, f[k])
        cfg = {k: info[k] for k in ("protocol", "inputs", "source")}
        cfg.update(
            fingerprint={k: digest(v) for k, v in updated.items()},
            file=sha(file),
            control=arm,
            design=meta["protocol"],
        )
        (out / "teacher.json").write_text(json.dumps(cfg, indent=2) + "\n")
        meta["arms"][arm] = dict(
            file=cfg["file"],
            classes=np.bincount(z, minlength=8).tolist(),
            unique=int(len(np.unique(source[:, seen]))),
        )
    for k in data:
        if k not in ("z", "y"):
            np.testing.assert_array_equal(cases["bank"][k], cases["same"][k])
    np.testing.assert_array_equal(
        cases["same"]["y"][:, same], cases["bank"]["y"][:, same]
    )
    np.testing.assert_array_equal(cases["same"]["z"], data["z"])
    print(meta["eligible"], meta["common"], meta["different"])
    (root / "library" / "study.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
