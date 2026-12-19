"""Versioned official log split and deterministic shared Stage 2 target tables."""
import numpy as np, json, os, yaml, hashlib, time
from pathlib import Path

root = Path(os.environ["P1"])
bank = Path(os.environ["NAV8"])
out = root / "design"
out.mkdir(exist_ok=True)


def read(k):
    return np.load(bank / (k + ".npy"), mmap_mode="r")


def save(k, v):
    tmp = out / (k + ".tmp.npy")
    np.save(tmp, v)
    tmp.replace(out / (k + ".npy"))


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def make_split():
    rows = json.loads(
        (Path(os.environ["BANK_ROOT"]) / "meta/train103.json").read_bytes()
    )
    cfg = yaml.safe_load(
        (
            Path(os.environ["G"])
            / "navsim/planning/script/config/training/default_train_val_test_log_split.yaml"
        ).read_bytes()
    )
    assert np.array_equal(read("tokens"), [r["token"] for r in rows])
    owner = {v: i for i, k in enumerate(["train_logs", "val_logs"]) for v in cfg[k]}
    assert not set(cfg["train_logs"]) & set(cfg["val_logs"])
    split = np.array([owner[r["log"]] for r in rows], dtype="int8")
    group = np.unique([r["log"].rsplit("_", 2)[0] for r in rows], return_inverse=True)[
        1
    ].astype("int16")
    assert not set(group[split == 0]) & set(group[split == 1])
    assert np.bincount(split).tolist() == [85109, 18179]
    gt = np.array([r["gt"] for r in rows], dtype="float32")
    save("gt", gt)
    save("group", group)
    save("split", split)
    hist = read("split")
    print(
        "official vs history", np.bincount(4 * split + hist, minlength=8).reshape(2, 4)
    )
    return split, group, hist


def draw(rows, offs, y, cumulative, seed):
    rng = np.random.default_rng([seed, 1957])
    masks = np.random.default_rng([seed, 1057])
    n = len(rows)
    sel = np.empty((200, n), dtype="int32")
    dropout = np.empty((200, n), bool)
    for start in range(0, n, 2048):
        stop = min(start + 2048, n)
        av = cumulative[start:stop]
        u = rng.random((200, stop - start))
        z = (u[:, :, None] >= av).sum(-1)
        ix = np.arange(stop - start)
        sizes = counts[rows[start:stop]][ix, z]
        assert sizes.min() >= 1
        pos = (
            offs[rows[start:stop]][None, :]
            + np.cumsum(counts[rows[start:stop]], 1)[ix, z]
            - sizes
            + (rng.random(sizes.shape) * sizes).astype("int32")
        )
        sel[:, start:stop] = order[pos]
        assert np.array_equal(z, y[sel[:, start:stop]])
        dropout[:, start:stop] = masks.random(u.shape) < 0.10
    assert np.all((sel >= offs[rows]) & (sel < offs[rows + 1]))
    save("select" + str(seed), sel)
    save("drop" + str(seed), dropout)
    # Independently scramble within each scene across epochs, preserving its exact label counts.
    random = np.random.default_rng([seed, 2047])
    neg = np.take_along_axis(
        y[sel],
        random.permuted(
            np.broadcast_to(np.arange(200, dtype="uint8")[:, None], sel.shape), axis=0
        ),
        axis=0,
    )
    assert np.array_equal(np.sort(neg, axis=0), np.sort(y[sel], axis=0))
    save("negative" + str(seed), neg)
    seen = np.zeros(len(y), bool)
    exposure = {}
    for j in range(200):
        seen[sel[j]] = True
        if (j + 1) in (1, 5, 20, 50, 100, 150, 200):
            u = np.flatnonzero(seen)
            logs = groups[rows]
            per_log = np.bincount(groups[scene[u]], minlength=162)
            raw = np.bincount(logs, minlength=162) * (j + 1)
            per_label = np.bincount(y[u], minlength=8)
            draws = np.bincount(y[sel[: j + 1]].ravel(), minlength=8)
            exposure[j + 1] = dict(
                unique=len(u),
                unique_class=per_label.tolist(),
                repeat_class=(draws - per_label).tolist(),
                unique_log=per_log.tolist(),
                repeat_log=(raw - per_log).tolist(),
            )
    return dict(
        indices=digest(sel),
        drop=digest(dropout),
        dropped=int(dropout.sum()),
        negative=digest(neg),
        exposure=exposure,
    )


if __name__ == "__main__":
    split, groups, hist = make_split()
    while not (root / "tracked.npz").exists():
        time.sleep(4)
    tracked = np.load(root / "tracked.npz")
    y = tracked["execution"]
    offs = read("offset").astype("int64")
    assert len(y) == offs[-1] and np.isin(y, np.arange(8)).all()
    scene = np.repeat(np.arange(len(split), dtype="int32"), np.diff(offs))
    code = scene * 8 + y
    order = np.argsort(code, kind="stable")
    counts = np.bincount(code, minlength=8 * len(split)).reshape(-1, 8)
    support = counts > 0
    save("support", support)
    save("label", y)
    save("gt_label", tracked["gt"])
    rows = np.flatnonzero(split == 0)
    av = support[rows].cumsum(1) / support[rows].sum(1)[:, None]
    split_info = []
    for k in (0, 1):
        mask = split == k
        plans = mask[scene]
        split_info.append(
            dict(
                frames=mask.sum().item(),
                plans=plans.sum().item(),
                multi=int((support[mask].sum(1) >= 2).sum()),
                logs=len(np.unique(groups[mask])),
                class_counts=counts[mask].sum(0).tolist(),
                sources=np.bincount(read("kind")[plans]).tolist(),
                map_execution=np.bincount(
                    (read("intent")[plans].astype(int) * 8 + y[plans]), minlength=64
                )
                .reshape(8, 8)
                .tolist(),
                historical=np.bincount(hist[mask], minlength=4).tolist(),
            )
        )
    summary = dict(
        folds=split_info,
        split=digest(split),
        gt=digest(tracked["gt"]),
        execution=digest(y),
        seeds={},
    )
    print(split_info, flush=True)
    for seed in (19, 37, 71):
        summary["seeds"][str(seed)] = draw(rows, offs, y, av, seed)
        (out / "tmp.json").write_text(json.dumps(summary, indent=2))
        (out / "tmp.json").replace(out / "exposure.json")
        print("ready", seed, flush=True)
