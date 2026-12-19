"""Unconditional metric decomposition. The same generated plans are also used by one.py."""
import argparse, os, json
from pathlib import Path
import numpy as np
from merge import PRIMARY, EXTRA
from followup import write


def main(src, dest):
    with np.load(src / "extended/replay.npz", allow_pickle=False) as d:
        names = d["names"].tolist()
        assert tuple(names) == PRIMARY + EXTRA
        n = len(names)
        s = d["score"].reshape(512, n, 4, 7)
        f = d["F"].reshape(512, n, 4).astype(bool)
        y = d["y"].astype(int).reshape(512, n, 4)
        z = d["choices"].T.astype(int)
        ids, fold, turn = d["parts"].T
    g = np.load(Path(os.environ["P1"]) / "design/group.npy")[ids]
    for tag, t in [("natural", 0), ("turn", 1)]:
        use = (fold == 2) & (turn == t)
        logs = np.unique(g[use])
        draws = np.random.default_rng(1957).integers(len(logs), size=(10000, len(logs)))

        def interval(v):
            a = np.array([v[use & (g == j)].mean() for j in logs])
            return [
                float(a.mean()),
                *np.quantile(a[draws].mean(1), [0.025, 0.975]).tolist(),
            ]

        results = {}
        values = {}
        for i, name in enumerate(names):
            if name == "B":
                continue
            hit = y[:, i] == z[:, i, None]
            good = f[:, i]
            r = s[:, i, :, 0] * good
            fp = s[:, i, :, 3] * good
            planned = z[:, i, None] + np.zeros_like(hit, dtype=int)
            tab = (
                lambda mask: np.bincount(
                    (8 * planned[mask] + y[:, i][mask]), minlength=64
                )
                .reshape(8, 8)
                .tolist()
            )
            targets = dict(
                hit_R=r * hit,
                miss_R=r * ~hit,
                hit_F=good & hit,
                miss_F=good & ~hit,
                hit_FP=fp * hit,
                miss_FP=fp * ~hit,
                hit90=good & hit & (r >= 0.90),
                hit80=good & hit & (r >= 0.80),
                low_request=planned == 0,
            )
            values[name] = targets
            results[name] = dict(
                level={k: interval(v) for k, v in targets.items()},
                requested_executed=tab(np.broadcast_to(use[:, None], hit.shape)),
                passed=tab(good & use[:, None]),
            )
        for i, name in enumerate(names):
            if name == "B":
                continue
            for ref in ["D0", "D10", "D0hr", "High", "VR"]:
                if name == ref:
                    continue
                j = names.index(ref)
                different = z[:, i, None] != z[:, j, None]
                same_class = y[:, i] == y[:, j]
                x = {
                    k: interval(v.astype(float) - values[ref][k])
                    for k, v in values[name].items()
                }
                x["switch"] = interval(different)
                x["switch_same"] = interval(same_class & different)
                x["switch_different"] = interval((~same_class) & different)
                x["unchanged_different"] = interval((~same_class) & ~different)
                results[name]["vs_" + ref] = x
        write(
            dest / (tag + "-decomposition.json"),
            dict(frames=int(use.sum()), logs=len(logs), models=results),
        )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("src", type=Path)
    a.add_argument("dest", type=Path)
    main(**vars(a.parse_args()))
