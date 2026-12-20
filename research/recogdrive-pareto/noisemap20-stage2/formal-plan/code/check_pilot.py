"""Validate numerical and scheduling checks on private one-host mini-runs."""

from pathlib import Path
import json
import hashlib
import argparse
import statistics
import math


BASE = Path(__file__).parent
KEYS = [
    "loss",
    "policy_loss",
    "kl",
    "bc",
    "V1",
    "F",
    "R",
    "M",
    "progress",
    "gate",
    "positive",
    "reward",
    "adv_std",
    "grad",
]


def file_hash(f):
    with f.open("rb") as handle:
        h = hashlib.sha256()
        for part in iter(lambda: handle.read(2**21), b""):
            h.update(part)
        return h.hexdigest()


def get(path):
    return json.loads(path.read_bytes())


def inspect(root, arm, folder, n, steps):
    d = root / folder / "train" / arm
    cfg = get(d / "config.json")
    assert cfg["arm"] == arm and cfg["mode"] == ("dry" if arm == "FullR" else "parity")
    assert cfg["protocol"] == file_hash(BASE / "protocol.md") and cfg[
        "data"
    ] == file_hash(BASE / "formal_data.py")
    assert cfg["code"] == file_hash(
        BASE / ("post_train.py" if n == 1 else "train_g.py")
    )
    assert cfg["global_batch"] == 64 and cfg["group"] == 16 and cfg.get("size", 1) == n
    if n > 1:
        assert cfg["driver"] == file_hash(BASE / "local_group.py")
    assert cfg["epoch"] == (100 if arm == "FullR" else 50)
    hist = [get(d / f"metrics{j:04}.json") for j in range(1, steps + 1)]
    for j, r in enumerate(hist, 1):
        assert j == r["step"] and r["arm"] == arm and r["fallback"] == 0
        assert r["paired"] == 8 * n and r["seconds"] > 0
        assert sum(r["histogram"]) == (64 if arm in ("FullR", "D0") else 0)
        if arm != "FullR":
            assert r["native"] == r["requests"] and not r["direct_checks"]
        if "weights" in r:
            assert r["weights"] == file_hash(d / f"step{j}.ckpt")
            if n > 1:
                assert len(r["synchronized"]) == 64
    assert "weights" in hist[-1]
    return cfg, hist


def compare(a, b):
    assert len(a) == len(b)
    if "requests" in a[0]:
        for x, y in zip(a, b):
            assert all(
                x[k] == y[k]
                for k in [
                    "step",
                    "batch",
                    "native",
                    "requests",
                    "switches",
                    "histogram",
                    "direct_checks",
                ]
            )
    diffs = {k: max(abs(x[k] - y[k]) for x, y in zip(a, b)) for k in KEYS if k in a[0]}
    assert all(math.isfinite(v) for v in diffs.values())
    return diffs


def summary(x):
    # Omit startup plus the two save points and the restart at 9 for every matched window.
    y = [v for v in x if v["step"] not in [1, 8, 9, len(x)]]
    return dict(
        steps=len(x),
        total_scores=1024 * len(x),
        last_weights=x[-1]["weights"],
        switches=sum(v["switches"] for v in x),
        checks=sum(v["direct_checks"] for v in x),
        windows=[v["step"] for v in y],
        durations=[v["seconds"] for v in y],
        avg_seconds=statistics.mean(v["seconds"] for v in y),
        avg_wait_max=statistics.mean(v["wait"] for v in y),
        avg_reduce=statistics.mean(v.get("reduction", 0.0) for v in y),
        peak_gib=max(v["gib"] for v in x),
        fallback=sum(v["fallback"] for v in x),
    )


def main(root, pilot, dest):
    out = {}
    for arm in ("A", "B", "D0", "FullR"):
        methods = {}
        if arm != "FullR":
            ref = [
                get(pilot / "train" / arm / f"metrics{j:03}.json") for j in range(1, 5)
            ]
            runs = [("local4", 4)]
            if arm in ("A", "B", "D0"):
                runs.insert(0, ("numerics", 1))
            n = 4
        else:
            ref = None
            runs = [("dry100", 1), ("local2", 2), ("local4", 4)]
            n = 16
        same = None
        for folder, p in runs:
            cfg, h = inspect(root, arm, folder, p, n)
            lock = {
                k: cfg[k]
                for k in [
                    "start",
                    "frozen",
                    "order",
                    "group",
                    "global_batch",
                    "trainable",
                    "epoch",
                    "selector",
                    "pilot",
                    "data",
                    "protocol",
                ]
            }
            if same is None:
                same = lock
            assert same == lock
            if ref is None:
                ref = h
            v = summary(h)
            v.update(
                versus_reference=compare(ref, h),
                elapsed=h[-1]["elapsed"],
                resume_at=8 if arm == "FullR" and p != 4 else None,
            )
            if p == 1:
                serial = h
            if arm != "FullR" and p == 4:
                v.update(versus_serial=compare(serial, h))
            print(
                arm, p, round(v["avg_seconds"], 3), max(v["versus_reference"].values())
            )
            methods[str(p)] = v
        out[arm] = dict(config=same, methods=methods)
    dest.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("root", "pilot", "dest"):
        cli.add_argument(name, type=Path)
    main(**vars(cli.parse_args()))
