"""Private v1 execution labels for training and observation-only split lists.

LABEL_ROOT is the completed noisemap19-intent-labels cache. BANK_ROOT owns
meta/train103.json. Never feed labels, scores, ground truth or motion summaries
to the deployed planner. Public checks need only NumPy and dataset.py.
"""
from collections import defaultdict
import importlib.util
import json
import os
from pathlib import Path

import numpy as np


def _bank():
    # Avoid shadowing project and framework modules named dataset.
    path = Path(__file__).resolve().parents[1] / "noisemap19-intent-labels" / "dataset.py"
    spec = importlib.util.spec_from_file_location("_vla_private_labels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.IntentBank()


def _log(row):
    return row["log"].rsplit("_", 2)[0]


def _draw(rows, bank, split, limit, seed):
    """Randomized prefixes are nested, log-balanced until each log is exhausted."""
    if split not in ("train", "cal", "eval"):
        raise ValueError("Select train, cal or eval explicitly")
    if limit is not None and (not isinstance(limit, int) or limit < 1):
        raise ValueError("limit should be a positive integer or None")
    tokens = bank.array("tokens")
    folds = bank.array("split")
    if len(rows) != len(tokens) or len(tokens) != len(folds):
        raise ValueError("Manifest and catalog lengths differ")
    owners = {}
    for i, r in enumerate(rows):
        if (tokens[i] != r["token"] or owners.setdefault(_log(r), folds[i]) != folds[i]):
            raise ValueError("Manifest token mismatch or source log crossing folds")
    pool = defaultdict(list)
    for i in bank.scenes(split):
        pool[_log(rows[i])].append(int(i))
    rng = np.random.default_rng(seed)
    logs = sorted(pool)
    for log in logs:
        rng.shuffle(pool[log])
    chosen = []
    while logs:
        rng.shuffle(logs)
        for log in logs:
            chosen.append(pool[log].pop())
            if len(chosen) == limit:
                return chosen
        logs = [log for log in logs if pool[log]]
    return chosen


def _manifest():
    return json.loads((Path(os.environ["BANK_ROOT"]) / "meta/train103.json").read_bytes())


def rows_for_p2(split="train", limit=2048, seed=19):
    """Unfiltered pre-action scene identifiers. No target array is opened."""
    bank, rows = _bank(), _manifest()
    return [dict(idx=i, log=rows[i]["log"], token=rows[i]["token"])
            for i in _draw(rows, bank, split, limit, seed)]


def _join(row, frame, shard, local):
    """Reorder catalog plans by retained execution group, never by row offset alone."""
    a, b = shard["offset"][local:local + 2]
    take = int(a) + np.flatnonzero(shard["kept"][a:b])
    g = shard["group"][take]
    order = np.argsort(g, kind="stable")
    if not np.array_equal(g[order], frame["group"]) or len(np.unique(g)) != len(g):
        raise ValueError("Missing, extra or duplicate group in private replay")
    inv = np.argsort(order)
    lab = shard["executed"][take]
    p, score = frame["p"][inv], shard["score"][take]
    track = shard["track"][take]
    motion = shard["continuous"][take]
    gt = np.asarray(row["gt"], dtype=np.float32)
    n = len(g)
    if (not np.array_equal(lab, frame["labels"][inv]) or not np.isin(lab, range(8)).all()
            or gt.shape != (8, 3) or p.shape != (n, 8, 3) or track.shape != (n, 8, 3)
            or score.shape != (n, 7) or motion.shape != (n, 10)
            or not np.isin(shard["source"][take], [0, 1]).all()
            or not (score[:, [1, 2, 4, 5, 6]] >= .999999).all()
            or not all(np.isfinite(v).all() for v in (p, track, gt, score, motion))):
        raise ValueError("Inconsistent training execution data")
    bins = {int(k): np.flatnonzero(lab == k) for k in np.unique(lab)}
    return dict(row=row, log=_log(row), natural=True, gt=gt, p=p, score=score,
                track=track, group=g, labels=lab, continuous=motion,
                plan_continuous=frame["continuous"][inv], bins=bins,
                ids=np.arange(n), support=np.isin(np.arange(8), list(bins)))


def load_train(limit=2048, seed=19):
    """Read all verified labels per sampled training frame, including empty frames.

    continuous[:, 6] and [:, 7] are tracked s4 and s2 minus half s4 (metres).
    The flag natural means there is no turn-enrichment in this sample. These
    are source-log-balanced training rows, not the v1 natural evaluation cohort.
    Use limit=None for the complete training fold.
    """
    bank, rows = _bank(), _manifest()
    chosen = _draw(rows, bank, "train", limit, seed)
    parts = defaultdict(list)
    for i in chosen:
        parts[i // 128 * 128].append(i)
    by_i = {}
    for start, indices in sorted(parts.items()):
        # Same layout as IntentBank.execution, but decode each shard only once.
        with np.load(bank.root / "execution" / f"{start:06d}.npz", allow_pickle=False) as z:
            shard = {k: z[k] for k in ("group", "offset", "kept", "source", "executed",
                                        "score", "continuous", "track")}
        for i in indices:
            row = dict(rows[i], idx=i)
            frame = bank.frame(i, "train", "execution", token=row["token"])
            by_i[i] = _join(row, frame, shard, i - start)
    return [by_i[i] for i in chosen]


def _test():
    class Tiny:
        def array(self, name):
            return arrays[name]

        def scenes(self, split):
            return np.flatnonzero(arrays["split"] == ("train", "cal", "eval").index(split))

    rows = [dict(token=str(i), log=f"scene{i//3}_a_b", gt=np.zeros((8, 3))) for i in range(12)]
    arrays = {"tokens": [r["token"] for r in rows], "split": np.repeat([0, 0, 1, 3], 3)}
    draw = _draw(rows, Tiny(), "train", None, 19)
    assert sorted(draw) == list(range(6)) and _log(rows[draw[0]]) != _log(rows[draw[1]])
    assert _draw(rows, Tiny(), "train", 3, 19) == draw[:3]
    frame = dict(group=np.array([5, 8, 11]), labels=np.array([1, 2, 3]),
                 p=np.repeat(np.arange(3)[:, None, None], 24).reshape(3, 8, 3),
                 continuous=np.zeros((3, 10)))
    shard = dict(group=np.array([8, 99, 11, 5]), offset=[0, 4, 4],
                 kept=np.array([1, 0, 1, 1]), source=np.array([1, 5, 0, 1]),
                 score=np.ones((4, 7)), continuous=np.ones((4, 10)),
                 executed=np.array([2, 7, 3, 1]), track=np.zeros((4, 8, 3)))
    one = _join(rows[0], frame, shard, 0)
    np.testing.assert_array_equal(one["p"][:, 0, 0], [1, 2, 0])
    np.testing.assert_array_equal(one["labels"], [2, 3, 1])
    assert not _join(rows[1], {k: v[:0] for k, v in frame.items()}, shard, 1)["bins"]
    arrays["split"][0] = 1
    try:
        _draw(rows, Tiny(), "train", 3, 19)
    except ValueError:
        return
    raise RuntimeError("Cross-split source was accepted")


if __name__ == "__main__":
    _test()
    print("Synthetic split and execution alignment checks passed")
