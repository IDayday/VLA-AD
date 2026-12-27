"""Freeze R35 training-fold strata before any new samples are observed."""
from pathlib import Path
import os
import numpy as np

SEED = 350071
BUDGET = 256


def draw(pool, log, budget=BUDGET):
    """Equal log rotation with independent within-log shuffling."""
    rng = np.random.default_rng(SEED)
    labels = rng.permutation(np.unique(log[pool]))
    buckets = [list(rng.permutation(pool[log[pool] == k])) for k in labels]
    chosen = []
    while len(chosen) < budget and any(buckets):
        for b in buckets:
            if b and len(chosen) < budget:
                chosen.append(b.pop())
    return np.asarray(chosen, dtype=np.int64)


def select(split, group, support, mask, ref, held):
    log = np.unique(group, return_inverse=True)[1].reshape(-1)
    train = np.setdiff1d(np.flatnonzero(split == 0), held)
    anchors = train[mask[train, 0].astype(bool)]
    pool = train[np.asarray(support[train][:, (1, 3)], bool).all(1)]
    # Do not exclude positive anchors from the independent witness sample.
    control = draw(pool, log)
    rows = np.union1d(anchors, control)
    if not len(rows):
        raise ValueError("empty training panel")
    return dict(rows=rows, log=log[rows], anchor=np.isin(rows, anchors),
                witness=np.isin(rows, control), dual_support=np.isin(rows, pool),
                ref=ref[rows, 0], pool_n=len(pool), seed=SEED)


def cuts(panel):
    a, w, s = [np.asarray(panel[k], bool) for k in ("anchor","witness","dual_support")]
    return dict(anchor=a, witness=w, anchor_dual=a & s, witness_outside=w & ~a)


def main():
    from panels import scores, save_json
    from engine34 import save_array
    from feed32 import design
    root = Path(os.environ["OUT35"])
    path = root / "private/panel.npz"
    if not path.exists():
        held = np.concatenate([scores(p, "D0", 0)["row"] for p in ("dev","extra")])
        with np.load(Path(os.environ["OUT34"]) / "private/reference/frozen.npz") as old:
            panel = select(design("split"), design("group"), design("support"),
                           old["mask"], old["ref"], held)
        save_array(path, **panel)
    with np.load(path) as data:
        groups = cuts(data)
        save_json(root / "public/panel.json", dict(seed=SEED, rows=len(data["rows"]),
                  witness_pool=int(data["pool_n"]), draw_limit=BUDGET,
                  groups={k:int(x.sum()) for k,x in groups.items()},
                  anchor_and_draw=int((groups["anchor"] & groups["witness"]).sum()),
                  reference_sums=data["ref"][groups["anchor"]].sum(0).tolist(),
                  paired_logical_scores=2*5*2*8*len(data["rows"])))


if __name__ == "__main__":
    main()
