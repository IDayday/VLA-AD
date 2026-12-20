"""Private direct replay for separately refitted heads, apart from frozen requests."""

import argparse
import json
from pathlib import Path
import numpy as np
from audit import validate, paired
from boundary import replay_original, flags
from generator_table import sha, digest
from summary_h import measures, write
from controls_g import ci, diff, scored, panel, direct, SCALES

SELECT = ("FullFP", "H3")


def evaluate(root, arm, j, w, world):
    a = panel(root, j)
    d = root / "g19/refit" / arm
    sig = json.loads((d / "refit-proof.json").read_bytes())["full"]["frozen"]
    meta = json.loads((d / "heads/fit.json").read_bytes())
    assert sig == meta["generator"]
    old = scored(root, j, a, arm, 60)
    assert sig == old["meta"]["weights"]
    rows = []
    for rank in range(world):
        with np.load(d / f"test-{j}-{rank}.npz") as f:
            assert (
                f["heads"] == meta["routes"]
                and f["weights"] == sig
                and f["world"] == world
            )
            assert f["code"] == sha(Path(__file__).with_name("refit_g.py"))
            np.testing.assert_array_equal(f["ids"], a["ids"][f["ix"]])
            rows.append([f[k] for k in ["p", "z", "ix"]])
    p, z, ix = [np.concatenate(u) for u in zip(*rows)]
    order = ix.argsort()
    np.testing.assert_array_equal(ix[order], np.arange(len(a["ids"])))
    p, z = p[order], z[order]
    assert p.shape == (len(z), 2, len(a["keys"]), 8, 3)
    target = d / f"replay-{j}.npz"
    if target.exists():
        with np.load(target) as u:
            assert (
                u["plans"] == digest(p)
                and u["weights"] == sig
                and u["code"] == sha(__file__)
            )
            np.testing.assert_array_equal(u["z"], z)
            y = u["y"]
            near = u["near"]
    else:
        y, geo = replay_original(a["ids"], p.reshape(len(p), -1, 8, 3), w)
        near = flags(geo, json.loads((root / "width.json").read_bytes())["width"])
        near = near.reshape(len(p), 2, -1)
        y = y.reshape(len(p), 2, -1, 9)
        validate(y[..., :7], y[..., 7].astype(bool), y[..., 8])
        with target.with_suffix(".tmp").open("wb") as f:
            np.savez(
                f, plans=digest(p), weights=sig, code=sha(__file__), z=z, y=y, near=near
            )
        target.with_suffix(".tmp").replace(target)
    prev = direct(a, old)
    now = {}
    report = {
        "frames": len(z),
        "logs": len(set(a["logs"])),
        "keys": a["keys"].tolist(),
        "generated": int(y[..., 0].size),
        "replayed": int(y[..., 0].size),
        "replay_digest": sha(target),
        "generator": sig,
    }

    def cell(v):
        return v["S"], v["F"] > 0, v["H"] > 0

    for t, k in enumerate(SELECT):
        out = measures(y[:, t], z[:, t], a["route"][:, 0])
        out.update(
            miss_near=(out["H"] == 0) & near[:, t],
            miss_far=(out["H"] == 0) & ~near[:, t],
        )
        now[k] = {m: out[m] for m in SCALES}
        same = a["route"][:, t + 1] == z[:, t]
        original = old["y"][:, 145:].reshape(len(z), 3, -1, 9)
        np.testing.assert_allclose(y[same, t], original[same, t + 1], rtol=0, atol=1e-6)
        delta = diff(now[k], prev[k])
        report[k] = dict(
            unchanged_frames=int(same.sum()),
            level=ci(now[k], a["logs"]),
            switch=ci(
                {"vs_frozen": ~same, "vs_D0": z[:, t] != a["route"][:, 0]}, a["logs"]
            ),
            refit_minus_frozen=ci(delta, a["logs"]),
            cells=paired(cell(prev[k]), cell(now[k]), a["logs"]),
        )
    report["H3_minus_FullFP"] = ci(diff(now["H3"], now["FullFP"]), a["logs"])
    return now, report


def main(root, dest, world, workers, arms):
    for j in (0, 1):
        a = panel(root, j)
        path = dest / str(len(a["logs"])) / "60"
        path.mkdir(exist_ok=True, parents=True)
        read = {}
        for arm in arms:
            v, rec = evaluate(root, arm, j, workers, world)
            read[arm] = v
            write(path / f"refit-{arm}.json", rec)
            print(j, arm, rec["replayed"], flush=True)
        if set(arms) == {"G0", "G2"}:
            diffed = {
                k: ci(diff(read["G2"][k], read["G0"][k]), a["logs"]) for k in SELECT
            }
            write(path / "deployment-delta.json", diffed)


if __name__ == "__main__":
    c = argparse.ArgumentParser()
    c.add_argument("root", type=Path)
    c.add_argument("dest", type=Path)
    c.add_argument("arms", nargs="+", choices=["G0", "G2"])
    c.add_argument("--world", type=int, default=8)
    c.add_argument("--workers", type=int, default=16)
    main(**vars(c.parse_args()))
