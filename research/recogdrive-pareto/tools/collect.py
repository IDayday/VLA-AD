"""Build anonymized per-session sufficient statistics from a trusted experiment directory.

No scene keys, file paths, embeddings, plans or checkpoints are written. No model execution.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

COLUMNS = "PDMS NC DAC EP TTC C DDC".split()
N = 12146
OUT = Path(__file__).resolve().parents[1] / "results"


def read(path):
    return json.loads(path.read_text())


def save(name, rows):
    assert rows
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def write_json(name, x):
    (OUT / name).write_text(json.dumps(x, indent=2, allow_nan=False) + "\n")


def collect(root):
    OUT.mkdir(exist_ok=True)
    refs = read(root / "meta/test_s0.json")
    assert len(refs) == len({r["token"] for r in refs}) == N
    logs, group = np.unique(
        [r["log"].rsplit("_", 2)[0] for r in refs], return_inverse=True
    )
    assert len(logs) == 44
    counts = np.bincount(group)
    totals, summary = [], []

    def record(key, a, check=None):
        assert a.shape == (N, 7) and np.isfinite(a).all()
        assert -1e-5 <= a.min() <= a.max() <= 100.00001
        score, nc, dac, ep, ttc, comfort, _ = (a / 100).T
        assert (
            np.max(abs(score - nc * dac * (5 * ep + 5 * ttc + 2 * comfort) / 12)) < 1e-7
        )
        mean = a.mean(0)
        if check is not None:
            np.testing.assert_allclose(
                mean, [check[c] for c in COLUMNS], atol=1e-7, rtol=0
            )
        summary.append(dict(model=key, **dict(zip(COLUMNS, mean))))
        sums = np.stack([np.bincount(group, v) for v in a.T], 1)
        for i, (n, row) in enumerate(zip(counts, sums)):
            totals.append(
                dict(model=key, session=i, scenes=n, **dict(zip(COLUMNS, row)))
            )

    histories = []
    for tag, sub, ext in [
        ("C2", "public", "horizon15/coupled/runs/public"),
        ("E170", "e170", "direct15/runs/e170"),
    ]:
        for base in (root / "whole15/runs" / sub, root / ext):
            for m in read(base / "history.json"):
                assert m["n"] == N and m["status"] == "COMPLETE"
                step = m["step"]
                folder = base / f"step-{step:05d}"
                rows = [None] * N
                for j in range(16):
                    rows[j::16] = read(folder / f"scores-{j:02d}.json")
                assert all(
                    (r["log"], r["token"], r["seed"])
                    == (z["log"], z["token"], z["seed"])
                    for r, z in zip(rows, refs)
                )
                for arm in ["base", "full"]:
                    record(
                        f"{tag}/{step}/{arm}",
                        np.asarray([r[arm] for r in rows]) * 100,
                        m[arm],
                    )
                histories.append(
                    dict(
                        route=tag,
                        joint=step,
                        cumulative=step + (15000 if tag == "C2" else 0),
                        base=m["base"]["PDMS"],
                        **{k: m["full"][k] for k in COLUMNS},
                        correction=m["full"]["PDMS"] - m["base"]["PDMS"],
                    )
                )
    for f in sorted((root / "study15/runs").glob("*/result.json")):
        key, seed, n = f.parent.name.split("-")
        info = read(f)
        assert info["n"] == N and info["status"] == "COMPLETE"
        with np.load(f.parent / "pred.npz") as p:
            assert p["tokens"].tolist() == [r["token"] for r in refs]
        with np.load(f.parent / "scores.npz") as z:
            for name in ["base", "control", "reserve", "boundary", "joint"]:
                record(f"{key}/{n}/{seed}/{name}", z[name], info["means"][name])
    for n, updates in [(8192, 1280), (32768, 320)]:
        p = root / f"study15/budget/{n}"
        assert read(p / "complete.json")["n"] == N
        with np.load(p / "pred.npz") as q:
            assert q["tokens"].tolist() == [r["token"] for r in refs]
        with np.load(p / "scores.npz") as z:
            for name in ["control", "reserve"]:
                record(f"budget/{n}/{updates}/{name}", z[name])
    arms = [
        "N16",
        "NoPref",
        "Plain",
        "G1",
        "Tangent",
        "Adaptive",
        "Recover",
        "Combined",
        "Split",
        "Relative",
    ]
    for k in arms:
        with np.load(root / f"findings15/{k}.npz") as z:
            record(f"pilot/{k}", z["native"])
    assert len(summary) == len({v["model"] for v in summary})
    save("sessions.csv", totals)
    save("scores.csv", summary)
    save("joint.csv", histories)
    old = read(root / "outputs/goal93/history.json")
    assert all(r["n"] == N for r in old)
    save(
        "pretraining.csv",
        [
            dict(
                arm=r["arm"],
                step=r["step"],
                PDMS=r["pdms"],
                **{k: r[k] for k in COLUMNS[1:]},
            )
            for r in old
        ],
    )
    write_json("probe.json", read(root / "study15/vote.json"))
    units = []
    for arm, sub in [
        ("Adaptive", "seek93"),
        ("Relative", "findings15"),
        ("A1B1", "factor15"),
    ]:
        for step in range(1, 65):
            d = read(root / f"{sub}/runs/{arm}/update_{step:03d}.json")
            assert d["arm"] == arm and d["step"] == step
            units.append(
                dict(
                    arm=arm, step=step, active=round(d["stats"][-1] * 64), possible=256
                )
            )
    save("pairs.csv", units)
    print(
        "Complete",
        len(summary),
        "models and conditions,",
        len(histories),
        "paired checkpoints",
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("root", type=Path)
    collect(arg.parse_args().root)
