"""Build a common private teacher tape from the original three independent training draws."""

import hashlib
import json
import os
from pathlib import Path
import argparse
import numpy as np

BASE = Path(os.environ["P1"])
DES = BASE / "design"
NAV = Path(os.environ["NAV8"])
EPOCHS = 4


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def teacher(dest):
    folder = BASE / "route-value/50/full"
    design = json.loads((folder / "fit.json").read_bytes())
    data = folder / "labels.npz"
    assert design["labels"] == sha(data)
    with np.load(data) as f:
        idx = f["row"].argsort()
        ids = f["row"][idx]
        s = f["score"][idx, :24].reshape(len(ids), 3, 8, 9)
        assert f["sha"] == design["generator"]
    parts = []
    for k in range(16):
        with np.load(folder / f"train-{k}.npz") as f:
            assert f["sha"] == design["generator"]
            np.testing.assert_array_equal(f["keys"], [631107, 631117, 631127])
            parts.append((f["row"], f["plans"][:, :24], f["pi"]))
    rows, p, pi = [np.concatenate(a) for a in zip(*parts)]
    j = rows.argsort()
    np.testing.assert_array_equal(ids, rows[j])
    pi = pi[j]
    p = p[j].reshape(len(ids), 3, 8, 8, 3)
    split = np.load(DES / "split.npy")
    log = np.load(DES / "group.npy")
    train = np.flatnonzero(split == 0)
    expected = np.sort(np.random.default_rng(416019).choice(train, 8192, replace=False))
    np.testing.assert_array_equal(ids, expected)
    assert not set(log[ids]) & set(log[split == 1])
    np.testing.assert_array_equal(
        s[..., 7], (s[..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1)
    )
    match = (s[..., 8] == np.arange(8)) & (s[..., 7] == 1)
    eligible = match & (s[..., 0] >= 0.90)
    allowed = eligible.sum(1) >= 2
    keep = np.flatnonzero(allowed.any(-1))
    assert len(keep) == 6642
    criterion = np.where(allowed, (match * s[..., 0]).sum(1), -1.0)
    z = np.where(criterion == criterion.max(1, keepdims=True), pi, -1.0).argmax(1)[keep]
    best = eligible[keep, :, z]
    assert (best.sum(-1) >= 2).all()
    rng = np.random.default_rng(137919)
    j = rng.random((EPOCHS, len(keep), 3))
    draw = np.where(best[None], j, -1.0).argmax(-1)
    assert eligible[keep[None], draw, z[None]].all()
    y = p[keep[None], draw, z[None]]
    selected = s[keep[None], draw, z[None]]
    assert y.shape == (EPOCHS, len(keep), 8, 3)
    assert np.isfinite(y).all()
    perm = np.stack([rng.permutation(len(keep)) for _ in range(EPOCHS)])
    old = np.load(DES / "select19.npy", mmap_mode="r")
    rows = rng.choice(len(train), size=(EPOCHS, len(keep) * 2), replace=False)
    epoch = rng.integers(0, 50, size=rows.shape)
    source = old[epoch, rows]
    labels = np.load(DES / "label.npy", mmap_mode="r")[source].astype(np.int64)
    data = dict(
        ids=ids[keep], z=z, y=y, perm=perm, tr=train[rows], plan=source, labels=labels
    )
    assert (split[data["tr"]] == 0).all()
    assert np.load(DES / "support.npy", mmap_mode="r")[data["tr"], labels].all()
    assert np.isfinite(np.load(NAV / "plan.npy", mmap_mode="r")[source]).all()
    np.savez(dest / "teacher.npz", **data)
    proof = dict(
        inputs=design["labels"],
        source=design["generator"],
        protocol=sha(Path(__file__).with_name("protocol.md")),
        counts=np.bincount(allowed.sum(1), minlength=9).tolist(),
        kept=len(keep),
        records=8192,
        calls=8192 * 8 * 3,
        train_logs=len(set(log[ids])),
        retained_logs=len(set(log[ids[keep]])),
        classes=np.bincount(z, minlength=8).tolist(),
        sft_classes=np.bincount(labels.ravel(), minlength=8).tolist(),
        track=selected.mean((0, 1))[:8].tolist(),
        same_first=float((z == pi[keep].argmax(-1)).mean()),
        fingerprint={k: digest(v) for k, v in data.items()},
        file=sha(dest / "teacher.npz"),
    )
    (dest / "teacher.json").write_text(
        json.dumps(proof, indent=2, allow_nan=False) + "\n"
    )
    print(
        {
            k: v
            for k, v in proof.items()
            if k in ["counts", "classes", "same_first", "kept", "track"]
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    teacher(p.parse_args().dest)
