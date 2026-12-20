"""Single-plan audit. Deduplicate identical (generator, row, request, key) calls only."""
import os, sys, time, json
import numpy as np
from stats20 import *
from export_bridge import cohort

KEYS = [91, 137]


def requests(name, ids):
    if name in ("A", "B", "IL"):
        return {name: np.full(len(ids), -1, dtype=int)}
    if name == "D0":
        a = dict(np.load(ROOT / "routes.npz"))
        row = a.pop("row")
        a.pop("sha")
    else:
        q = np.load(ROOT / ("high" if name == "High" else "neg") / "predictions.npz")
        a = {name: q["pi"].argmax(1), name + "R": q["choice"]}
        row = q["row"]
    ix = np.argsort(row)[np.searchsorted(np.sort(row), ids)]
    np.testing.assert_array_equal(row[ix], ids)
    return {k: v[ix] for k, v in a.items()}


def generate(names, rank, world):
    import torch, extract, curve, solo, table
    from intent_model import create

    extract.device()
    tokens = np.load(Path(os.environ["NAV8"]) / "tokens.npy")
    ids = cohort()[128:][rank::world]
    for name in names.split(","):
        dst = ROOT / "direct" / name / f"{rank}.npz"
        dst.parent.mkdir(exist_ok=True, parents=True)
        if dst.exists():
            raise FileExistsError(dst)
        r = requests(name, ids)
        z = np.column_stack(list(r.values()))
        if name == "IL":
            model = create("A", "il").cuda().eval()
            stamp = sha(Path(os.environ["IL_CKPT"]))
        else:
            model, stamp = table.load(name)
        plans = []
        elapsed = []
        with torch.inference_mode():
            for i, row in enumerate(ids):
                t = str(tokens[row])
                x = curve.read(row, t)
                if hasattr(model.action_head, "route"):
                    assert int(curve.route(model, x).argmax()) == z[i, 0]
                cache = {}
                for k in KEYS:
                    eps = torch.tensor(
                        curve.rng(t, k, "control").standard_normal((6, 1, 8, 3)),
                        device="cuda",
                        dtype=torch.float32,
                    )
                    for label in np.unique(z[i]):
                        torch.cuda.synchronize()
                        start = time.monotonic()
                        cache[label, k] = solo.solve(
                            model, x, eps.clone(), int(max(label, 0))
                        )
                        elapsed.append(time.monotonic() - start)
                plans.append([[cache[label, k] for k in KEYS] for label in z[i]])
        extract.write(
            dst,
            row=ids,
            z=z,
            names=list(r),
            keys=KEYS,
            p=plans,
            elapsed=elapsed,
            sha=stamp,
        )
        print(name, rank, len(elapsed), np.median(elapsed), flush=True)
        del model


def score(names):
    import label, multiprocessing as mp

    with mp.get_context("fork").Pool(14, initializer=label.replay.init) as pool:
        for name in names.split(","):
            folder = ROOT / "direct" / name
            files = [dict(np.load(f)) for f in folder.glob("[0-9]*.npz")]
            assert len({str(u["sha"]) for u in files}) == 1
            rows = cohort()[128:]
            ix = np.argsort(np.concatenate([f["row"] for f in files]))[
                np.argsort(np.argsort(rows))
            ]

            def join(k):
                return np.concatenate([f[k] for f in files])[ix]

            np.testing.assert_array_equal(join("row"), rows)
            r = requests(name, rows)
            z = join("z")
            np.testing.assert_array_equal(z, np.column_stack(list(r.values())))
            for u in files:
                np.testing.assert_array_equal(u["names"], list(r))
                np.testing.assert_array_equal(u["keys"], KEYS)
            plans = join("p")
            uniq = []
            inverse = []
            for j in range(len(rows)):
                _, first, index = np.unique(
                    z[j], return_index=True, return_inverse=True
                )
                uniq.append(plans[j, first].reshape(-1, 8, 3))
                inverse.append(index)
            scores = list(pool.imap(label.execute, zip(rows, uniq)))
            y = np.stack(
                [a.reshape(-1, len(KEYS), 9)[i] for a, i in zip(scores, inverse)]
            )
            elapsed = np.concatenate([u["elapsed"] for u in files])
            assert sum(map(len, uniq)) == len(elapsed)
            np.savez(
                folder / "scores.npz",
                row=rows,
                names=list(r),
                y=y,
                z=z,
                elapsed=elapsed,
                sha=files[0]["sha"],
            )
            print(name, y.shape, len(elapsed), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score(sys.argv[2])
    else:
        generate(sys.argv[1], *map(int, sys.argv[2:]))
