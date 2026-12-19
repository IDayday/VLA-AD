"""Preserve verified full Lightning checkpoints and versioned development records."""
from pathlib import Path
import argparse, os, time, json, hashlib, math, shutil, traceback, fcntl
import torch
from cadence import epochs, POLICY

root = Path(os.environ["P1"])


def load(f):
    return json.loads(f.read_text())


def write(f, d):
    data = json.dumps(d, indent=2, allow_nan=False) + "\n"
    if f.exists() and f.read_text() == data:
        return
    tmp = f.with_suffix(".tmp")
    tmp.write_text(data)
    tmp.replace(f)


def digest(f):
    h = hashlib.sha256()
    with f.open("rb") as fd:
        for block in iter(lambda: fd.read(4 * 2**20), b""):
            h.update(block)
    return h.hexdigest()


def inspect(path, epoch, steps):
    obj = torch.load(path, weights_only=False, map_location="meta")
    assert obj["epoch"] == epoch - 1 and obj["global_step"] == steps * epoch
    assert obj["state_dict"] and obj.get("loops")
    full = bool(obj.get("optimizer_states")) and bool(obj.get("lr_schedulers"))
    return bool(full)


def archive(src, folder, e, steps, full):
    target = folder / f"epoch{e:03d}-step{steps*e}-{'full' if full else 'weights'}.ckpt"
    side = target.with_suffix(".json")
    if side.exists():
        record = load(side)
        assert target.exists() and target.stat().st_size == record["bytes"]
        return record
    tmp = target.with_suffix(".part")
    if not target.exists():
        # last.ckpt is mutable. Check the source both before and after copying.
        st = src.stat()
        if st.st_size < 1:
            raise IOError("empty source")
        h = hashlib.sha256()
        with src.open("rb") as inp, tmp.open("wb") as out:
            for block in iter(lambda: inp.read(4 * 2**20), b""):
                h.update(block)
                out.write(block)
            out.flush()
            os.fsync(out.fileno())
        now = src.stat()
        assert (st.st_size, st.st_mtime_ns, st.st_ino) == (
            now.st_size,
            now.st_mtime_ns,
            now.st_ino,
        )
        assert tmp.stat().st_size == st.st_size
        assert inspect(tmp, e, steps) == full
        checksum = digest(tmp)
        assert checksum == h.hexdigest()
        tmp.replace(target)
    else:
        assert inspect(target, e, steps) == full
        checksum = digest(target)
    r = dict(
        epoch=e,
        step=steps * e,
        sha256=checksum,
        bytes=target.stat().st_size,
        file=target.name,
        full=full,
    )
    write(side, r)
    print("pinned", folder.name, e, r["sha256"][:12], full, flush=True)
    return r


def curve(run, e):
    alias = run.split("-")[0]
    legacy = root / "epoch1" / alias
    if e == 1 and run in ("B-19", "D0-19") and (legacy / "report.json").exists():
        return legacy
    return root / "curves" / str(e) / run


def track(run):
    task = root / "formal" / run
    if not (task / "progress.jsonl").exists():
        return False
    spec = load(task / "config.json")
    steps = spec["steps"]
    assert not spec["probe"] and f"{spec['arm']}-{spec['seed']}" == run
    events = [
        json.loads(line)
        for line in (task / "progress.jsonl").read_text().splitlines()
        if '"phase": "epoch"' in line
    ]
    if not events:
        return False
    vals = {}
    for ev in events:
        e = ev["epoch"]
        assert ev["step"] == e * steps and math.isfinite(
            ev["metrics"]["val/loss_epoch"]
        )
        vals[e] = ev["metrics"]["val/loss_epoch"]
    best = min(vals, key=lambda e: (vals[e], e))
    out = root / "sota" / run
    out.mkdir(exist_ok=True, parents=True)
    points = epochs(spec["epochs"])
    wanted = sorted({e for e in points if e in vals} | {best})
    index = {}
    pending = []
    for e in wanted:
        base = out / f"epoch{e:03d}-step{steps*e}"
        bestfile = task / "checkpoints" / f"best-epoch={e-1}-step={steps*e}.ckpt"
        roll = task / "checkpoints" / "last.ckpt"
        frozen = task / f"epoch{e}.ckpt"
        saved = out / (base.name + "-full.json")
        try:
            if saved.exists() or bestfile.exists():
                record = archive(bestfile, out, e, steps, True)
            elif e == max(vals) and roll.is_file() and inspect(roll, e, steps):
                record = archive(roll, out, e, steps, True)
            elif frozen.exists() and e < max(vals):
                record = archive(frozen, out, e, steps, False)
            else:
                pending.append(e)
                continue
        except Exception as exc:
            print("retry", run, e, type(exc).__name__, str(exc)[:130], flush=True)
            pending.append(e)
            continue
        index[e] = record
    scores = {"val_loss": {best: vals[best]}}
    has_reports = set()
    for e, r in index.items():
        if e not in points:
            continue
        report = curve(run, e) / "report.json"
        if not report.exists():
            continue
        a = load(report)[POLICY["development_stratum"]]
        assert a["control"]["keys"] == 1 and a["control"]["scenes"] == 128
        metrics = dict(
            dev_solo_PDMS=a["solo"]["PDMS"],
            dev_solo_F=a["solo"]["F"],
            dev_coverage_K64=a["coverage"]["0-64"]["classes"],
        )
        if spec["arm"] not in ("A", "B"):
            metrics["dev_pair_both"] = a["control"]["paired"]["both_correct"]
        for k, v in metrics.items():
            assert math.isfinite(v)
            scores.setdefault(k, {})[e] = v
        has_reports.add(e)
    champions = {}
    for k, v in scores.items():
        direction = POLICY["promote"][k]
        winner = min(v, key=lambda e: ((1 if direction == "min" else -1) * v[e], e))
        if winner not in index:
            continue
        champions[k] = dict(**index[winner], value=v[winner], direction=direction)
        # No symlink or hard link to a rolling checkpoint.
        write(out / (k + ".json"), champions[k])
    if "val_loss" not in champions:
        return False
    record = dict(
        run=run,
        latest_epoch=max(vals),
        selection="val_loss",
        best=champions,
        pending=pending,
        requested=points,
        scored=sorted(has_reports),
        snapshots=sorted(index),
    )
    write(out / "index.json", record)
    return max(vals) >= spec["epochs"] and not pending and set(points) == has_reports


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--node", required=True)
    args = ap.parse_args()
    base = root / "sota"
    base.mkdir(exist_ok=True)
    lock = (base / (args.node + ".lock")).open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.set_num_threads(1)
    while True:
        done = []
        for run in args.runs:
            try:
                done.append(track(run))
            except Exception:
                traceback.print_exc()
                done.append(False)
                if args.once:
                    raise
        write(
            base / (args.node + ".json"),
            dict(utc=time.time(), runs=args.runs, done=done),
        )
        if args.once or all(done):
            break
        time.sleep(18)


if __name__ == "__main__":
    main()
