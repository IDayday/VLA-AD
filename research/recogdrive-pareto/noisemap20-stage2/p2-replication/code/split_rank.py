"""Cross request order and probability magnitudes for the same observation.
The two hybrids are post-hoc, with no use of rewards for constructing either.
"""

import json
import argparse
from pathlib import Path
import numpy as np
from held_contrasts import ARMS, ROOT, policy, bootstrap, measure


def transfer(mass, order):
    perm = np.argsort(-order, axis=-1, kind="stable")
    rank = np.argsort(perm, axis=-1)
    v = np.take_along_axis(-np.sort(-mass, axis=-1), rank, axis=-1)
    np.testing.assert_array_equal(np.sort(v), np.sort(mass))
    np.testing.assert_array_equal(v.argmax(-1), order.argmax(-1))
    return v


def cross(train, model, prior, table, proj):
    a, b = [policy(train, model, step, prior) for step in (0, 1600)]
    tied = np.diff(np.sort(-a), axis=-1) == 0
    assert not tied[..., :5].any()
    assert (a == a.max(-1, keepdims=True)).sum(-1).max() == 1
    # Split ties by class id and bound the effect of all ways of splitting
    # the bottom three. Total variation is at most their combined mass.
    bound = 100 * float(
        ((np.sort(b)[..., :3].sum(-1) * tied.any(-1)) @ proj).mean(-1).max()
    )
    assert not np.any(np.diff(np.sort(b), axis=-1) == 0)

    def score(p):
        return np.einsum("safz,fzm,fl->aslm", p, table, proj, optimize=True)

    x00, x01, x10, x11 = map(score, (a, transfer(b, a), transfer(a, b), b))
    p0, p1 = [score(np.eye(8)[p.argmax(-1)]) for p in (a, b)]
    changed = (a.argmax(-1) != b.argmax(-1)).astype(float)
    n = proj.shape[-1]
    ci = bootstrap(n)
    d = {
        "original": x00,
        "old_rank_new_mass": x01,
        "new_rank_old_mass": x10,
        "trained": x11,
        "net": x11 - x00,
        "mass_first": x01 - x00,
        "rank_first": x10 - x00,
        "mass_last": x11 - x10,
        "rank_last": x11 - x01,
        "mass": 0.5 * ((x01 - x00) + (x11 - x10)),
        "rank": 0.5 * ((x10 - x00) + (x11 - x01)),
        "interaction": x11 - x01 - x10 + x00,
        "top1_change": p1 - p0,
    }
    np.testing.assert_allclose(d["mass"] + d["rank"], d["net"], atol=3e-16)

    def collect(arr):
        return {
            metric: v
            for metric, v in ci(arr).items()
            if metric in ("R", "PDMS", "F", "M", "F90", "progress")
        }

    out = {
        "initial_tail_ties": int(tied[0, 0].any(-1).sum()),
        "tie_order_max_change_points": bound,
    }
    for i in (0, 3):
        out[ARMS[i]] = {k: collect(v[i]) for k, v in d.items()}
        out[ARMS[i]]["top_switch_pct"] = 100 * float((changed[:, i] @ proj).mean())
    out["balanced_minus_iid"] = {k: collect(v[3] - v[0]) for k, v in d.items()}
    return out


def analyze(epoch, train, bank, out):
    folders = (
        dict(fixed="50", relative="50r", bounded="50b")
        if epoch == 50
        else {z: z for z in ("fixed", "relative", "bounded")}
    )
    seen = set()
    for fold, path, n, keys in [
        (2, bank, 256, [91, 137]),
        (3, train / f"extra{epoch}" / "extra", 620, [383113, 383117]),
    ]:
        with np.load(path / "D0" / "scored.npz") as f:
            idx = np.argsort(f["idx"])
            ix = idx[f["fold"][idx] == fold]
            ids = f["idx"][ix]
            prior = f["pi"][ix].astype(float)
        split = np.load(ROOT / "design/split.npy")
        groups = np.load(ROOT / "design/group.npy")
        assert len(ids) == len(set(ids)) == n and (split[ids] == 1).all()
        logs, z = np.unique(groups[ids], return_inverse=True)
        assert len(logs) == {256: 13, 620: 31}[n] and not (
            set(logs) & (seen | set(groups[split == 0]))
        )
        seen.update(logs)
        proj = np.eye(len(logs))[z] / np.bincount(z)
        answer = dict(
            epoch=epoch,
            frames=n,
            keys=keys,
            logs=len(logs),
            steps=1600,
            trained_seeds=[19, 37, 71],
            tie_break="class id, all ties at ranks 6-8",
        )
        for model in ["D0", "neg"]:
            with np.load(path / model / "scored.npz") as f:
                idx = np.argsort(f["idx"])
                ix = idx[f["fold"][idx] == fold]
                np.testing.assert_array_equal(f["idx"][ix], ids)
                mask = np.isin(f["keys"], keys)
                assert mask.sum() == 2 and f["F"].shape[-2:] == (8, 16)
                table = measure(f, mask)[ix]
            answer[model] = {}
            for mode, directory in folders.items():
                item = cross(train / directory, model, prior, table, proj)
                answer[model][mode] = item
                if model == "D0":
                    print(
                        epoch,
                        n,
                        mode,
                        *[
                            np.round(item["balanced"][k]["R"], 3)
                            for k in ("mass", "rank", "rank_last", "top1_change")
                        ],
                    )
        (out / f"rank-{epoch}-{n}.json").write_text(
            json.dumps(answer, allow_nan=False, indent=2) + "\n"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("study50", "study100", "banks", "out"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for epoch, train in [(50, args.study50), (100, args.study100)]:
        analyze(epoch, train, args.banks / str(epoch), args.out)
