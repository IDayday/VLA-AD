"""Reconstruct every virtual rank and verify common request, noise and target streams."""

import argparse
import json
from pathlib import Path
import numpy as np
from generator_table import sha, digest
from train_final import ARMS, data_order, step_seeds


def audit(src, destination, limit):
    def read(f):
        return json.loads(f.read_bytes())

    src = Path(src)
    probes = not limit
    assert not probes
    rows = src / "final"
    cfg = [read(rows / k / "config.json") for k in ARMS]
    tr = [read(rows / k / "trace.json") for k in ARMS]
    meta = read(src / "table.json")
    assert meta["table"] == sha(src / "targets.npz")
    with np.load(src / "targets.npz") as a:
        data = dict(a)
    for k, v in data.items():
        assert digest(v) == meta["fingerprints"][k]
    identity = None
    for k, c in zip(ARMS, cfg):
        assert (
            c["arm"] == k
            and c["slots"] == digest(data[k])
            and c["targets"] == meta["table"]
        )
        prior = src / "train" / k
        receipt = read(rows / k / "resume.json")
        assert tr[ARMS.index(k)][:5985] == read(prior / "trace.json")
        assert receipt["config"] == sha(prior / "config.json") and receipt[
            "trace"
        ] == sha(prior / "trace.json")
        assert receipt["state"] == sha(prior / "rolling.pt")
        assert receipt["lr_at_resume"] == c["lr_schedule"]["60"]
        assert (
            receipt["lr_after_epoch"]
            == read(prior / "config.json")["lr_schedule"]["60"]
        )
        common = {n: v for n, v in c.items() if n not in ("arm", "slots")}
        if identity is None:
            identity = common
        assert common == identity and c["code"] == sha(
            Path(__file__).with_name("train_final.py")
        )
    max_steps = min(map(len, tr))
    steps = (
        3 if probes else 6650 if limit >= 6650 else limit if limit > 0 else max_steps
    )
    assert max_steps >= steps > 0
    orders = np.stack(
        [data_order(e, meta["seed"], len(data["rows"])) for e in range(50, 60)]
    )
    assert digest(orders) == identity["order"]
    counts = []
    changed = np.zeros(4, dtype=int)
    random = []
    for k in range(steps):
        e, j = divmod(k, 665)
        sel = orders[e, :, j * 16 : (j + 1) * 16].ravel()
        actual_ids = data["rows"][sel]
        req = data["z"][e, sel].astype("int64")
        seeds = step_seeds(meta["seed"], 50 + e, j)
        values = [v[k] for v in tr]
        for a in values:
            assert (
                a["count"] == len(sel) and a["step"] == k + 1 and a["epoch"] == e + 51
            )
            assert (
                a["rows"] == digest(actual_ids)
                and a["seeds"] == digest(seeds)
                and a["requests"] == digest(req)
            )
            assert a["lr"] == identity["lr_schedule"][str(51 + e)]
            assert (
                np.isfinite([a["loss"], a["norm"], a["peak"]]).all() and a["loss"] > 0
            )
        for field in ("noise", "times"):
            assert (
                len(set(v[field] for v in values)) == 1 and len(values[0][field]) == 64
            )
        random.append([bytes.fromhex(values[0][field]) for field in ("noise", "times")])
        counts.append(len(sel))
        a, b, c = (data[arm][e, sel] for arm in ARMS)
        changed += np.array(
            [data["mask"][e, sel].sum(), (a != b).sum(), (a != c).sum(), (b != c).sum()]
        )
    assert len(set(q[0] for q in random)) == steps
    diag = {}
    for arm, trace in zip(ARMS, tr):
        p = rows / arm
        curve = trace[:steps]
        summary = dict(
            max_gib=max(v["peak"] for v in curve),
            median_seconds=float(np.median([v["seconds"] for v in curve])),
            skips_retried=sum(v["retries"] for v in curve),
            last_loss=float(np.mean([v["loss"] for v in curve[-100:]])),
            epochs=[
                dict(
                    epoch=e + 51,
                    steps=len(curve[e * 665 : (e + 1) * 665]),
                    mean=float(
                        np.mean([v["loss"] for v in curve[e * 665 : (e + 1) * 665]])
                    ),
                )
                for e in range((steps + 664) // 665)
            ],
        )
        if steps in (3325, 6650):
            for e in range(55, 51 + steps // 665, 5):
                rec = read(p / f"epoch{e}.json")
                assert (
                    rec["sha"] == sha(p / f"epoch{e}.ckpt")
                    and rec["step"] == e * 665
                    and rec["frozen"] == identity["frozen"]
                )
                summary[str(e)] = rec["sha"]
        if probes or steps == 6650:
            finish = read(p / "done.json")
            assert finish["config"] == sha(p / "config.json") and finish[
                "trace"
            ] == sha(p / "trace.json")
            assert (
                finish["steps"] == steps
                and finish["frames"] == sum(counts)
                and identity["frozen"] == finish["frozen"]
            )
            summary["done"] = finish
        diag[arm] = summary
    report = dict(
        common=identity,
        completed_steps=steps,
        frames=sum(counts),
        order=identity["order"],
        innovations=digest(np.array(random, dtype="S32")),
        counts=changed.tolist(),
        arms=diag,
    )
    print(
        steps,
        sum(counts),
        changed.tolist(),
        {k: round(v["median_seconds"], 2) for k, v in diag.items()},
    )
    if destination:
        destination.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("src", type=Path)
    a.add_argument("--destination", type=Path)
    a.add_argument("--limit", type=int, default=-1)
    audit(**vars(a.parse_args()))
