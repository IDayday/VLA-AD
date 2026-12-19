"""Independent CPU audit of completed batches via V1 full polygons and original array conversion."""
import argparse, hashlib, json, time, os
from pathlib import Path
import multiprocessing as mp
import numpy as np
import online_score as online


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def write(path, data):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def load(path):
    return json.loads(path.read_text())


def result(pair):
    i, idx, plans, old = pair
    ref, x, c = online.replay.sim(online.data[idx], plans, False)
    o = c.ego_state.rear_axle
    lab = online.classify(online._relative(x, [o.x, o.y, o.heading]))
    f = online._passed(ref)
    assert old.shape == (len(plans), 9) and ref.shape == (len(plans), 7)
    assert np.isfinite(old).all() and np.isfinite(ref).all()
    diff = abs(old[:, :7] - ref)
    ds = diff.max(-1)
    dr = abs(old[:, 7] * old[:, 0] - f * ref[:, 0])
    hits = ((ref[:, 0] >= 0.9) & f) != ((old[:, 0] >= 0.9) & (old[:, 7] > 0))
    changed = np.column_stack(
        (ds > 0.0, ds > 1e-6, old[:, 7] != f, old[:, 8] != lab, hits, dr > 1e-6)
    )
    return (
        i,
        [*diff.max(0), dr.max()],
        changed.sum(0).tolist(),
        int(len(plans)),
        dr.sum(),
    )


def audit(pool, inputs):
    n = len(inputs)
    calls = 0
    seen = set()
    mx = np.zeros(8)
    events = np.zeros(6, dtype=np.int64)
    bad = []
    total = 0.0
    for i, m, c, count, dr in pool.imap_unordered(result, inputs, chunksize=1):
        assert i not in seen
        seen.add(i)
        mx = np.maximum(mx, m)
        events += c
        if any(c[1:]):
            bad.append(int(i))
        calls += count
        total += dr
    assert seen == set(range(n))
    return dict(
        groups=n,
        calls=calls,
        max_abs=mx.tolist(),
        counts=events.tolist(),
        bad=sorted(bad),
        sum_abs_R=float(total),
    )


def study(pool, args, seed, block, hashes):
    begin = time.monotonic()
    folder = args.run / str(seed)
    first = block * 25 + 1
    last = first + 24
    name = f"b{first:04d}-{last:04d}"
    src = folder / (name + ".npz")
    target = args.out / f"{seed}-{block:02d}.json"
    note = load(src.with_suffix(".json"))
    assert note["first"] == first and note["seed"] == seed and note["last"] == last
    assert note["file"] == digest(src)
    if target.exists():
        record = load(target)
        assert record["file"] == note["file"] and record["hashes"] == hashes
        return record
    with np.load(src, allow_pickle=False) as z:
        ix, p, m, check = [z[k] for k in ["idx", "plan", "score", "check"]]
    assert ix.shape == (25, 16)
    assert p.shape == (25, 4, 16, 16, 8, 3) and m.shape == (25, 4, 16, 16, 9)
    data = [
        (t * 16 + i, ix[t, i], p[t, :, i].reshape(-1, 8, 3), m[t, :, i].reshape(-1, 9))
        for t, i in np.ndindex(ix.shape)
    ]
    record = audit(pool, data)
    assert record["calls"] == 25600
    record.update(
        file=note["file"],
        hashes=hashes,
        seed=seed,
        block=block,
        online_check=check[..., :4].sum((0, 1)).astype(int).tolist(),
        wall=time.monotonic() - begin,
    )
    write(target, record)
    return record


def held(pool, args, fold, hashes):
    src = args.run / (fold + ".npz")
    target = args.out / (fold + ".json")
    note = load(src.with_suffix(".json"))
    assert note["file"] == digest(src) and note["replay"]["sha"] == hashes["scenes"]
    with np.load(src, allow_pickle=False) as z:
        p, m = z["plan"], z["score"]
    n = note["frames"]
    assert p.shape == (n, 3, 6, 4, 2, 8, 3) and m.shape == (n, 3, 6, 4, 2, 9)
    data = [(i, i, p[i].reshape(-1, 8, 3), m[i].reshape(-1, 9)) for i in range(n)]
    record = audit(pool, data)
    assert record["calls"] == 144 * n == note["single_calls"]
    record.update(file=note["file"], hashes=hashes, fold=fold)
    write(target, record)
    return record


def run(args):
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    assert 1 <= args.workers <= 64
    assert 0 <= args.start < args.stop <= 64
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    t = time.monotonic()
    hashes = {
        "scenes": online.preload(args.fold),
        "script": digest(Path(__file__)),
        "replay": digest(Path(online.replay.__file__)),
    }
    if args.fold == "train":
        assert hashes["scenes"] == load(args.run / "score-meta.json")["sha"]
    print("preloaded", args.fold, round(time.monotonic() - t, 2), flush=True)
    bad = 0

    def log(row):
        nonlocal bad
        bad += len(row["bad"])
        print(
            row.get("seed", "held"),
            row.get("block", args.fold),
            round(time.monotonic() - t, 2),
            max(row["max_abs"]),
            row["counts"],
            flush=True,
        )

    with mp.get_context("fork").Pool(
        args.workers, initializer=online.replay.init
    ) as pool:
        if args.fold == "train":
            for seed in args.seed:
                for block in range(args.start, args.stop):
                    log(study(pool, args, seed, block, hashes))
                    if bad and args.stop_early:
                        raise RuntimeError("inspect unexpected score changes")
        else:
            log(held(pool, args, args.fold, hashes))
    assert not bad, bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seed", type=int, nargs="+", default=[19, 37, 71])
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--fold", choices=["train", "cal", "eval"], default="train")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=64)
    ap.add_argument("--stop-early", action="store_true")
    run(ap.parse_args())
