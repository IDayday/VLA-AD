"""Prepare a fixed scene manifest and independent scored banks with no P1 checkpoint.

The only files meant to leave the private server are final, anonymized summaries.
"""
import argparse
import json
import lzma
import os
from pathlib import Path
import sys

import numpy as np
from mf_export import REV, SHA, noise_for

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "noisemap19-intent-learning"))
from cache8 import _index, _passed, _relative
from maneuvers import classify


def scenes(fold, limit):
    """Match v1's natural scenes in order without reading C2 or the label archive."""
    data = json.loads((Path(os.environ["PILOT82"]) / "samples.json").read_text())
    rows = [{k: row[k] for k in ("idx", "log", "token")}
            for row, natural in _index(data)[0][fold] if natural]
    if not rows or len({r["token"] for r in rows}) != len(rows):
        raise ValueError("Missing or duplicate scenes")
    return rows[:limit]


def read_export(directory, token, seed):
    with np.load(directory / (token + ".npz"), allow_pickle=False) as a:
        if a["token"].item() != token or a["seed"].item() != seed or a["revision"].item() != REV:
            raise ValueError("Export identity mismatch")
        p, pi = a["p"], a["pi"]
        np.testing.assert_array_equal(a["noise"], noise_for(token, seed, 16))
    if (p.shape != (8, 16, 8, 3) or pi.shape != (8,) or not np.isfinite(p).all()
            or not np.isclose(pi.sum(), 1.) or np.any(pi < 0)):
        raise ValueError("Malformed candidate export")
    return p.reshape(128, 8, 3), pi


def score(rows, directory):
    # Same VLA-AD scorer as v1. No use of C2, original generation environment,
    # IntentBank, ground-truth route choices, or precomputed ex-post labels.
    sys.path[:0] = [str(ROOT / "code" / child) for child in ("noisemap19", "b14", "")]
    import replay
    manifest = json.loads((directory / "manifest.json").read_text())
    seed = int(manifest["seed"])
    if (manifest["revision"] != REV or manifest["checkpoint_sha256"] != SHA or
            manifest["repeats"] != 16 or manifest["scenes"] != len(rows)):
        raise ValueError("Wrong checkpoint, generation length, or split")
    replay.init()
    pool = []
    for i, row in enumerate(rows):
        p, pi = read_export(directory, row["token"], seed)
        raw = lzma.decompress(replay.retry(lambda: replay.metric(row).read_bytes()))
        matrix, world, cache = replay.sim(raw, p, False)
        if matrix.shape != (128, 7) or not np.isfinite(matrix).all():
            raise ValueError("Malformed V1 output")
        if i == 0:
            a = [0, 9, 47, 101]
            m, w, _ = replay.sim(raw, p[a], False)
            np.testing.assert_allclose(m, matrix[a], atol=1e-5, rtol=1e-6)
            np.testing.assert_allclose(w, world[a], atol=1e-5, rtol=1e-6)
        base = cache.ego_state.rear_axle
        track = _relative(world, [base.x, base.y, base.heading])
        pool.append(dict(pi=pi, label=classify(track).reshape(8, 16),
                         F=_passed(matrix).reshape(8, 16),
                         PDMS=matrix[:, 0].reshape(8, 16), NC=matrix[:, 1].reshape(8, 16)))
    return pack(rows, pool, seed, "ManeuverFlow")


def pack(rows, pool, seed, source):
    return dict(source=np.array(source), seed=np.array(seed),
                log=np.asarray([r["log"].rsplit("_", 2)[0] for r in rows]),
                token=np.asarray([r["token"] for r in rows]),
                **{k: np.stack([o[k] for o in pool]) for k in pool[0]})


def offline(rows, seed):
    """CPU-only finite-action positive control. All underlying candidates have passed F.

    Uniform over eight requests. Sampling with replacement within observed classes.
    Unobserved requests consume a slot with zero utility, not a physical safety label.
    """
    from cache8 import _decode
    from maneuvers import prepare
    base = Path(os.environ["LAST"]) / "roads"
    full = json.loads((Path(os.environ["PILOT82"]) / "samples.json").read_text())
    by_id = {int(r["idx"]): r for r in full["natural"]}
    rng = np.random.default_rng(seed)
    pool = []
    for row in rows:
        r = by_id[int(row["idx"])]
        if r["token"] != row["token"]:
            raise ValueError("Wrong archived scene")
        with np.load(base / f"{row['idx']}.npz", allow_pickle=False) as data:
            item = _decode(r, True, data)
        prepare([item])
        labels = np.full((8, 16), -1, dtype=int)
        reward = np.zeros((8, 16))
        for k, choices in item["bins"].items():
            labels[k] = k
            reward[k] = item["score"][rng.choice(choices, size=16, replace=True), 0]
        pool.append(dict(pi=np.full(8, .125), label=labels, F=labels >= 0,
                         NC=(labels >= 0).astype(float), PDMS=reward))
    return pack(rows, pool, seed, "archive")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=("tokens", "score", "archive"))
    ap.add_argument("--fold", choices=("train", "cal", "eval"), default="cal")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--export", type=Path)
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    if (a.limit is not None and a.limit <= 0) or a.out.exists():
        ap.error("Use a positive limit and a new output path")
    os.umask(0o077)
    rows = scenes(a.fold, a.limit)
    if a.task == "tokens":
        with a.out.open("x") as f:
            f.writelines(row["token"] + "\n" for row in rows)
        print(a.fold, len(rows), "scenes")
        return
    if a.task == "score":
        if not a.export:
            ap.error("Need --export with a completed manifest")
        bundle = score(rows, a.export)
        if a.seed is not None and int(bundle["seed"]) != a.seed:
            raise ValueError("Wrong upstream key")
    else:
        if a.seed is None:
            ap.error("Need --seed")
        bundle = offline(rows, a.seed)
    with a.out.open("xb") as f:
        np.savez_compressed(f, **bundle)
    print(a.fold, len(rows), "scenes", str(bundle["source"]), "key", int(bundle["seed"]))


if __name__ == "__main__":
    main()
