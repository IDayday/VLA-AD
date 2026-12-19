"""All V1 library plans on the original source-log split, without a same-lane gate.

Only the eight-class loader uses the full roads archive. The caller handles
class assignment and within-class deduplication. Never pass a row's GT, cached
scores or future tracks to the deployed planner.
"""
from collections import defaultdict
from functools import lru_cache
import json
import lzma
import os
from pathlib import Path

import numpy as np


counts = {}


def _log(row):
    return row["log"].rsplit("_", 2)[0]


def _index(samples):
    owner, rows, tokens, natural = {}, {}, {}, set()
    for split in ("pilot", "fit", "cal", "eval"):
        for r in samples[split]:
            if owner.setdefault(_log(r), split) != split:
                raise ValueError("Source log appears in multiple folds")
    for stratum in ("natural", "turn"):
        for r in samples[stratum]:
            i, token = int(r["idx"]), r["token"]
            prior = rows.setdefault(i, r)
            if (prior["token"] != token or prior["log"] != r["log"]
                    or tokens.setdefault(token, i) != i):
                raise ValueError("Inconsistent archived scene index")
            if stratum == "natural":
                natural.add(i)
    folds = {s: [] for s in ("train", "cal", "eval")}
    missing = []
    for i, r in rows.items():
        fold = owner.get(_log(r))
        if fold is None:
            missing.append(r)
            continue
        folds["train" if fold in ("pilot", "fit") else fold].append((r, i in natural))
    info = dict(natural=len(natural), turn=len(samples["turn"]), unique=len(rows),
                overlap=len(natural) + len(samples["turn"]) - len(rows),
                unmapped_frames=len(missing), unmapped_logs=len(set(map(_log, missing))),
                unmapped_natural=sum(int(r["idx"]) in natural for r in missing))
    info["splits"] = {
        k: dict(frames=len(v), logs=len({_log(r) for r, _ in v}),
                natural=sum(n for _, n in v), turn_only=sum(not n for _, n in v))
        for k, v in folds.items()
    }
    return folds, info


def _relative(x, origin):
    """World-frame rear-axle poses to initial ego-frame poses, yaw in radians."""
    x = np.asarray(x, dtype=np.float64)
    base = np.asarray(origin, dtype=np.float64)
    cs, sn = np.cos(base[2]), np.sin(base[2])
    xy = (x[..., :2] - base[:2]) @ np.array([[cs, -sn], [sn, cs]])
    yaw = x[..., 2:] - base[2]
    return np.concatenate([xy, np.arctan2(np.sin(yaw), np.cos(yaw))], axis=-1)


def _passed(score):
    return (score[:, [1, 2, 4, 5, 6]] >= .999999).all(axis=1)


def _decode(row, natural, src):
    p, x, score = src["p"], src["x"], src["score"]
    source = src["source"]
    n = len(p)
    if (not n or p.shape != (n, 8, 3) or score.shape != (n, 7)
            or x.shape != (n, 41, 3) or source.shape != (n,)
            or source[-1] != 2 or not np.isin(source[:-1], (0, 1)).all()
            or not np.array_equal(p[-1], np.asarray(row["gt"], dtype="f"))):
        raise ValueError("Unexpected archive layout or reference GT mismatch")
    passed = _passed(score)
    if not np.array_equal(passed, src["F"]):
        raise ValueError("Stored F disagrees with V1 component scores")
    # roadset.physical archives the t=0 state and 40 tracked steps at 10 Hz.
    # Use the reference initial pose even if there are no valid proposals.
    if not np.allclose(x[:, 0], x[-1, 0], atol=1e-5, rtol=0):
        raise ValueError("Initial pose varies within a scene")
    ids = np.flatnonzero(passed & (source != 2))
    track = _relative(x[ids, 5::5], x[-1, 0])
    if not all(np.isfinite(v).all() for v in (track, p[ids], p[-1], score[ids])):
        raise ValueError("Non-finite archived plan, track or scores")
    return dict(row=row, log=_log(row), p=p[ids], score=score[ids],
                track=track, gt=p[-1].copy(), natural=natural)


def load(split):
    """Return all split frames, including those with zero non-GT F-passing targets."""
    if split not in ("train", "cal", "eval"):
        raise ValueError("Expected train, cal, or eval")
    sample = json.loads((Path(os.environ["PILOT82"]) / "samples.json").read_bytes())
    folds, info = _index(sample)
    counts.clear()
    counts.update(info)
    folder = Path(os.environ["LAST"]) / "roads"
    out = []
    for row, natural in folds[split]:
        with np.load(folder / f"{int(row['idx'])}.npz", allow_pickle=False) as src:
            out.append(_decode(row, natural, src))
    return out


@lru_cache(maxsize=1)
def _scorer():
    from bridge import _environment
    _environment()
    from run import replay
    replay.init()
    return replay


def _simulate(row, plans):
    replay = _scorer()
    raw = lzma.decompress(replay.retry(lambda: replay.metric(row).read_bytes()))
    score, world, cache = replay.sim(raw, plans, False)
    a = cache.ego_state.rear_axle
    return score, _relative(world, [a.x, a.y, a.heading])


def _batched(rows, plans, simulate):
    rows = list(rows)
    p = np.asarray(plans)
    n = len(rows)
    if p.shape != (n, 8, 3) or not np.isfinite(p).all():
        raise ValueError("Expected finite plans in [N,8,3]")
    groups = defaultdict(list)
    for j, row in enumerate(rows):
        groups[int(row["idx"])].append(j)
    score, track = np.empty((n, 7)), np.empty((n, 8, 3))
    for ids in groups.values():
        r = rows[ids[0]]
        if any(rows[j]["token"] != r["token"] or rows[j]["log"] != r["log"] for j in ids):
            raise ValueError("Conflicting identities for one replay scene")
        s, t = simulate(r, p[ids])
        if s.shape != (len(ids), 7) or t.shape != (len(ids), 8, 3):
            raise ValueError("Unexpected simulator output shape")
        score[ids], track[ids] = s, t
    if not np.isfinite(score).all() or not np.isfinite(track).all():
        raise ValueError("Non-finite V1 replay")
    return dict(track=track, F=_passed(score), NC=score[:, 1], PDMS=score[:, 0])


def replay8(rows, plans):
    """One V1 scoring call per scene, preserving input order. Single-thread only."""
    return _batched(rows, plans, _simulate)


def _test():
    def row(i):
        return dict(idx=i, token=str(i), log=f"scene{i}_a_b", gt=np.zeros((8, 3)))
    a, b, c, d = map(row, range(4))
    folds, info = _index(dict(natural=[a, b], turn=[a, c, d], pilot=[a], fit=[],
                              cal=[b], eval=[c]))
    assert info["overlap"] == 1 and info["unmapped_logs"] == 1
    assert folds["train"][0][1] and not folds["eval"][0][1]
    s = np.ones((3, 7))
    s[1, 5] = 0.
    x = np.zeros((3, 41, 3)) + [5., 3., np.pi / 2]
    x[:, :, 1] += np.arange(41) / 5
    x[:, -1, 2] -= 2 * np.pi
    src = dict(p=np.zeros((3, 8, 3)), x=x, score=s, source=np.arange(3), F=_passed(s))
    y = _decode(a, True, src)
    np.testing.assert_allclose(y["track"][0, :, 0], np.arange(1, 9))
    np.testing.assert_allclose(y["track"][0, :, 1:], 0, atol=1e-12)
    s[0, 1] = 0.
    src["F"] = _passed(s)
    assert _decode(a, True, src)["track"].shape == (0, 8, 3)
    calls = []

    def fake(r, plans):
        calls.append(r["idx"])
        return np.ones((len(plans), 7)), plans
    p = np.arange(72.).reshape(3, 8, 3)
    got = _batched([a, b, a], p, fake)
    assert calls == [0, 1]
    np.testing.assert_array_equal(got["track"], p)


if __name__ == "__main__":
    _test()
    print("Synthetic cache8 checks passed")
