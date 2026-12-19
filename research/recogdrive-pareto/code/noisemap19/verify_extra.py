"""Replay the complete experiment via the unaccelerated V1 conversion and polygon path."""

from pathlib import Path
import os, sys, json, multiprocessing as mp, concurrent.futures as cf, numpy as np, time

D = Path(__file__).resolve().parent
import kernel
import replay
import inventory

s = sys.argv[1]


def root(phase):
    return D / "verify" / phase / s


def check(job):
    phase, j, l, r = job
    a = data[phase][j]
    ix = int(a["idx"][l])
    assert ix == r["idx"] and a["token"][l] == r["token"]
    p = a["p"][l]
    if phase == "base1" and "target" in r:
        yy = np.array(r["target"], "f")
        p = np.concatenate([p, yy])
        t = r["token"]
        assert set(r["sta"]) <= set(index[t])
        q = kernel.c.retry(
            lambda: np.load(
                inventory.D / tab[t] / "candidates.npy", allow_pickle=False
            )[r["sta"]]["trajectories"]
        )
        assert np.array_equal(q.astype("f"), yy[2:])
    replay.fast = False
    o = replay.run(r, p)
    n = len(p)
    y = o["score"]
    xy = o["xy"]
    lane = o["lane"]
    diff = np.max(abs(a["score"][l, :n] - y), axis=0)
    dxy = np.max(abs(a["xy"][l, :n] - xy))
    dl = int((a["lane"][l, :n] != lane).sum())
    return (ix, diff, dxy, dl, y, xy, lane)


if __name__ == "__main__":
    paired = json.loads((D / "paired.json").read_bytes())
    rd = json.loads((D / "random.json").read_bytes())
    rows = {r["idx"]: r for r in rd + paired}
    tab = {v["token"]: v["scene_path"] for v in inventory.tokens()}
    index = {
        v["token"]: v["auxiliary_indices"]
        for v in inventory.read(inventory.T)["records"]
    }
    for phase in sys.argv[2:]:
        start = time.monotonic()
        out = root(phase)
        out.mkdir(parents=True, exist_ok=False)
        src = D / phase / s
        while not (src / "OK").is_file():
            time.sleep(2)
        data = {phase: {}}

        def one(j):
            with np.load(src / f"{j:02d}.npz") as f:
                data[phase][j] = {
                    k: f[k] for k in ("p", "idx", "token", "score", "lane", "xy")
                }

        with cf.ThreadPoolExecutor(5) as t:
            list(t.map(one, range(16)))
        if phase.startswith("ctrl"):
            for a in data[phase].values():
                a["idx"] = np.array([paired[int(i)]["idx"] for i in a["idx"]])
        jobs = [
            (phase, j, l, rows[int(a["idx"][l])])
            for j, a in data[phase].items()
            for l in range(len(a["p"]))
        ]
        assert len(set(j[-1]["idx"] for j in jobs)) == len(jobs)
        print("ready", phase, len(jobs), time.monotonic() - start, flush=True)
        with mp.get_context("fork").Pool(48, initializer=replay.init) as pool:
            seen = 0
            diff = []
            dxy = []
            dl = []
            buffer = {}
            for ix, dy, dx, nl, y, x, l in pool.imap_unordered(
                check, jobs, chunksize=3
            ):
                diff.append(dy)
                dxy.append(dx)
                dl.append(nl)
                buffer[ix] = (y, x, l)
                seen += 1
                if seen % 512 == 0:
                    print(
                        phase,
                        seen,
                        "max",
                        np.max(diff, axis=0),
                        max(dxy),
                        sum(dl),
                        round(time.monotonic() - start, 2),
                        flush=True,
                    )
        for j, a in data[phase].items():
            for w, ix in enumerate(a["idx"]):
                y, x, l = buffer[int(ix)]
                for key, v in zip(["score", "xy", "lane"], (y, x, l)):
                    a[key][w, : len(v)] = v
            np.savez(
                out / f"{j:02d}.npz",
                **{k: a[k] for k in ("idx", "score", "xy", "lane")},
            )
        rec = dict(
            phase=phase,
            n=seen,
            plans=sum(len(t[0]) for t in buffer.values()),
            maxdiff=np.max(diff, axis=0).tolist(),
            count=np.sum(np.asarray(diff) > 0, axis=0).tolist(),
            maxxy=float(max(dxy)),
            nxy=int(np.count_nonzero(dxy)),
            lanes=sum(dl),
            sta_direct=4096 if phase == "base1" else 0,
            seconds=time.monotonic() - start,
        )
        print(rec, flush=True)
        (out / "pass.json").write_text(json.dumps(rec, indent=2))
