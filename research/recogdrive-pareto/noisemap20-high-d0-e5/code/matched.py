"""Collect matched formal checkpoints offline, keeping the existing D0 constant."""
import argparse, fcntl, hashlib, json, os, sys, subprocess, time, traceback
from pathlib import Path
from cadence import epochs

p = Path(os.environ["P1"])
q = Path(os.environ["QROOT"])
src = Path(__file__).resolve().parents[2] / "noisemap20-high-d0" / "code"


def load(f):
    return json.loads(f.read_text())


def scored(root, e):
    path = root / "sota/D0-19/index.json"
    return path.exists() and e in load(path)["scored"]


def compare_archive(root, epoch):
    import torch
    from comparison import sha

    directory = root / "sota/D0-19"
    archived = sorted(directory.glob(f"epoch{epoch:03d}-step{665*epoch}-*.json"))[0]
    desc = load(archived)
    path = directory / desc["file"]
    assert path.stat().st_size == desc["bytes"] and sha(path) == desc["sha256"]
    source = root / "formal/D0-19" / f"epoch{epoch}.ckpt"

    def weights(f):
        obj = torch.load(f, weights_only=False, map_location="cpu")
        assert obj["epoch"] == epoch - 1 and obj["global_step"] == 665 * epoch
        return obj["state_dict"]

    a, b = weights(path), weights(source)
    assert a.keys() == b.keys()
    h = hashlib.sha256()
    for k in sorted(a):
        assert torch.equal(a[k], b[k])
        h.update(k.encode() + b"\0")
        h.update(a[k].contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return dict(
        epoch=epoch,
        step=epoch * 665,
        frozen=sha(source),
        archive=desc["sha256"],
        full=desc["full"],
        tensors=len(a),
        state=h.hexdigest(),
    )


def collect(e, folder):
    target = folder / str(e)
    if (target / "verified.json").exists():
        return True
    if not (scored(p, e) and scored(q, e)):
        return False
    target.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, "-B", str(src / "comparison.py"), str(e), str(target)],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(Path(__file__).with_name("retention.py")),
            str(e),
            str(target / "retention.json"),
        ],
        check=True,
    )
    a = {k: compare_archive(root, e) for k, root in [("full", p), ("high", q)]}
    tr = load(target / "train.json")
    assert all(tr[k]["weights"] == x["frozen"] for k, x in a.items())
    assert a["full"]["state"] != a["high"]["state"]
    tmp = target / "verified.tmp"
    tmp.write_text(json.dumps(a, indent=2, allow_nan=False) + "\n")
    tmp.replace(target / "verified.json")
    print("matched", e, flush=True)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=0)
    ap.add_argument("--epoch", type=int, choices=epochs(200))
    args = ap.parse_args()
    folder = q / "matched"
    folder.mkdir(exist_ok=True)
    lock = (folder / "collect.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    limit = time.monotonic() + args.seconds
    while True:
        pending = []
        for e in [args.epoch] if args.epoch else epochs(200):
            try:
                if collect(e, folder):
                    continue
            except Exception:
                if not args.seconds:
                    raise
                traceback.print_exc()
            pending.append(e)
        t = folder / "status.tmp"
        t.write_text(json.dumps(dict(utc=time.time(), pending=pending)))
        t.replace(folder / "status.json")
        if not pending:
            return
        if time.monotonic() >= limit:
            break
        time.sleep(45)
    if args.epoch:
        raise SystemExit("Still waiting for paired evaluation")


if __name__ == "__main__":
    main()
