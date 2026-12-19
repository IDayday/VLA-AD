"""Compute paired intervention reports and check the unguided path before interpreting them."""
import os, json, sys, time, multiprocessing as mp
import numpy as np
from pathlib import Path
from score_curve import work, root, group, support, report, mean, replay

steps = [80, 60, 40, 20, 0]
names = ["0", "0.5", "1", "1.5", "2", "3"] + [
    s + str(t) for t in steps for s in ("only", "omit")
]
base = names.index("1")


def one(args):
    d, j = args
    file = d / f"{j}.npz"
    target = d / f"score{j}.npz"
    if target.exists():
        return
    while not file.exists():
        time.sleep(1)
    q = dict(np.load(file))
    p = q.pop("p")
    assert p.shape == (16, 17, 8, 3)
    result = work((int(q["i"]), p.reshape(-1, 8, 3)))
    q.update(
        {
            k: v.reshape(16, 17, *v.shape[1:])
            for k, v in zip(("s", "f", "y", "plan", "x"), result)
        }
    )
    with target.with_suffix(".tmp").open("wb") as file:
        np.savez_compressed(file, **q)
    target.with_suffix(".tmp").replace(target)


def analyze(d, refdir):
    data = [dict(np.load(d / f"score{j}.npz")) for j in range(512)]
    refs = dict(np.load(refdir / "private.npz"))
    index = {i: j for j, i in enumerate(refs["row"])}
    ids = np.array([int(q["i"]) for q in data])
    assert len(set(ids)) == 512 and sorted(index) == sorted(ids)
    iy = np.array([index[i] for i in ids])
    s, f, y, plan, x = [
        np.stack([q[k] for q in data]) for k in ["s", "f", "y", "plan", "x"]
    ]
    delta = abs(s[:, base] - refs["score"][iy, :17])
    out = dict(
        parity=dict(
            execution_changes=int((y[:, base] != refs["y"][iy, :17]).sum()),
            F_changes=int((f[:, base] != refs["F"][iy, :17]).sum()),
            PDMS_max=float(delta[:, :, 0].max()),
            PDMS_mean=float(delta[:, :, 0].mean()),
            plan_coordinate_max=max(float(q["parity"]) for q in data),
        ),
        measurements={},
        layers={},
    )
    timed = [json.loads(str(q["timing"])) for q in data if str(q["timing"]) != "{}"]
    for key in ["0", "1", "1.5"]:
        pairs = np.array([q[key] for q in timed])
        out["measurements"][key] = dict(
            count=len(timed),
            ms_median=float(np.median(pairs[:, 0])),
            peak_allocated_bytes=int(np.max(pairs[:, 1])),
            forward_calls=5,
            rows_through_DiT=17 * 5 * (2 if key == "1.5" else 1),
        )
    for fold in [1, 2]:
        for turn in [0, 1]:
            mask = np.array(
                [int(q["fold"]) == fold and int(q["turn"]) == turn for q in data]
            )
            g = group[ids[mask]]
            w = support[ids[mask]]
            layer = {}
            L = 8 * fold
            for j, key in enumerate(names):
                labels = y[mask, j, :L]
                valid = f[mask, j, :L]
                stats = report(
                    labels.reshape(-1, fold, 8), valid.reshape(-1, fold, 8), w, g
                )
                stats.pop("directed")
                solo = dict(
                    F=mean(f[mask, j, 16], g),
                    PDMS=mean(s[mask, j, 16, 0], g),
                    NC=mean(s[mask, j, 16, 1], g),
                    progress=mean(s[mask, j, 16, 3], g),
                )
                layer[key] = dict(
                    control=stats,
                    solo=solo,
                    share_changed_from_w1=mean(labels != y[mask, base, :L], g),
                    request_F=mean(valid, g),
                    plan_exec_change=mean(plan[mask, j, :L] != labels, g),
                )
            out["layers"][f"{fold}-{turn}"] = layer
    return out


if __name__ == "__main__":
    d = Path(sys.argv[1])
    refdir = Path(sys.argv[2])
    start = time.time()
    with mp.get_context("fork").Pool(
        int(os.environ.get("WORKERS", "3")), initializer=replay.init
    ) as pool:
        for n, _ in enumerate(
            pool.imap_unordered(one, [(d, j) for j in range(512)]), 1
        ):
            if n % 32 == 0:
                print(n, time.time() - start, flush=True)
    stats = analyze(d, refdir)
    (d / "guidance.json").write_text(
        json.dumps(stats, separators=(",", ":"), allow_nan=False)
    )
    print("done", stats["parity"], time.time() - start)
