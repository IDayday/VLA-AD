"""Independent single-plan contrasts at fixed RL steps and matched scoring budgets."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from contrasts import intervals


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def summarize(root, specs, fold):
    dir = root / "eval"
    first = np.load(dir / f"{specs[0]}-{fold}-metrics.npz")
    ids = first["ids"]
    group = np.load(Path(os.environ["P1"]) / "design/group.npy")[ids]
    n = len(set(group))
    assert (len(ids), n) == [(256, 13), (992, 31)][fold]
    ci, means = intervals(group)
    report = dict(
        fold=fold,
        frames=len(ids),
        source_logs=n,
        keys=first["keys"].tolist(),
        policies={},
        pairs={},
    )
    observed = {}
    for spec in specs:
        p = dir / f"{spec}-{fold}.npz"
        m = dir / f"{spec}-{fold}-metrics.npz"
        policy = np.load(p)
        a = np.load(m)
        assert digest(p) == str(a["source"])
        for r in (policy, a):
            np.testing.assert_array_equal(r["ids"], ids)
            np.testing.assert_array_equal(r["keys"], first["keys"])
        score = a["score"]
        v, nc, dac, ep, ttc, comfort, ddc, f, y = np.moveaxis(score, -1, 0)
        np.testing.assert_array_equal(
            f.astype(bool), (score[..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1)
        )
        np.testing.assert_allclose(
            v, nc * dac * (ep * 5 + ttc * 5 + comfort * 2) / 12, atol=1e-6
        )
        stats = dict(
            PDMS=v,
            NC=nc,
            DAC=dac,
            progress=ep,
            TTC=ttc,
            comfort=comfort,
            DDC=ddc,
            F=f,
            R=f * v,
            F90=(v >= 0.9) * f,
            Flow=(v < 0.8) * f,
        )
        if (a["z"] >= 0).all():
            same = a["z"][:, None] == y
            stats.update(
                match=same,
                M=f * same,
                MP=f * same * ep,
                correct_R=f * same * v,
                wrong_R=f * ~same * v,
            )
        observed[spec] = dict(
            stats={k: np.asarray(x, float) for k, x in stats.items()}, z=a["z"]
        )
        report["policies"][spec] = dict(
            weight=str(policy["sha"]),
            score_digest=digest(m),
            direct_checks=len(policy["checks"]),
            max_direct_error=float(policy["checks"].max()),
            stats={k: ci(x) for k, x in stats.items()},
            key_PDMS=[float(means(u).mean()) for u in v.T],
        )
    contrasts = [
        (s, s.split("-")[0] + "-0")
        for s in specs
        if not s.endswith("-0") and "refresh" not in s
    ]
    for j in (0, 32, 64, 128, 160, 192):
        for left, right in (
            ("VR", "D0"),
            ("D0", "A"),
            ("B", "A"),
            ("replay", "A"),
            ("extra", "A"),
            ("D0", "B"),
            ("VR", "A"),
            ("VR", "B"),
            ("HR", "D0"),
            ("HR", "B"),
            ("HR", "A"),
            ("replay", "D0"),
            ("extra", "D0"),
            ("replay", "extra"),
            ("replay", "B"),
            ("extra", "B"),
        ):
            contrasts.append((f"{left}-{j}", f"{right}-{j}"))
    for b in ("A", "B", "D0"):
        contrasts += [
            ("VR-128", b + "-160"),
            ("refresh-128", b + "-192"),
            ("refresh-128", b + "-128"),
        ]
    contrasts += [
        ("replay-128", "D0-0"),
        ("extra-128", "D0-0"),
        ("refresh-128", "VR-128"),
        ("refresh-128", "VR-0"),
        ("refresh-128", "D0-0"),
    ]
    for left, right in contrasts:
        if not (left in observed and right in observed):
            continue
        lhs, rhs = observed[left], observed[right]
        a, b = lhs["stats"], rhs["stats"]
        paired = {k: ci(v - b[k]) for k, v in a.items() if k in b}
        if "M" in a and "M" in b:
            paired["switch"] = ci(lhs["z"] != rhs["z"])
            if left.split("-")[0] == right.split("-")[0]:
                assert paired["switch"][0] == 0
        paired["won_F"] = ci(a["F"] * (1 - b["F"]))
        paired["lost_F"] = ci(b["F"] * (1 - a["F"]))
        report["pairs"][left + "_vs_" + right] = paired
    return report


def run(root, dest):
    specs = []
    for arm in ("A", "B", "D0", "VR", "refresh", "replay", "extra", "HR"):
        for step in (0, 32, 64, 128, 160, 192):
            name = f"{arm}-{step}"
            if all(
                (root / "eval" / f"{name}-{f}-metrics.npz").exists() for f in range(2)
            ):
                specs.append(name)
    assert specs
    stats = [summarize(root, specs, f) for f in range(2)]
    dest.write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    for t in stats:
        print(t["frames"], "PDMS F R MP")
        for name in specs:
            c = t["policies"][name]["stats"]
            print(
                name,
                *[
                    round(c[k][0], 2) if k in c else "-"
                    for k in ("PDMS", "F", "R", "MP")
                ],
            )
        for pair in (
            "D0-32_vs_D0-0",
            "D0-128_vs_D0-0",
            "VR-128_vs_VR-0",
            "VR-128_vs_D0-160",
            "refresh-128_vs_B-192",
        ):
            if pair in t["pairs"]:
                print(pair, np.round(t["pairs"][pair]["PDMS"], 2).tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("dst", type=Path)
    a = p.parse_args()
    run(a.work, a.dst)
