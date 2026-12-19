from split_ic import *
from data19 import join
import sys


def load(part):
    path = X / "deploy" / part
    rr = get(X / "samples.json")["eval" if part == "eval" else "cal"]
    files = sorted(path.glob("*.npz"))
    assert len(files) == 16
    a = join(
        [
            {k: z[k] for k in ("idx", "token", "score", "p", "energy", "sat", "error")}
            for f in files
            for z in [np.load(f)]
        ],
        rr,
    )
    keys = get(path / "arms.json")
    assert a["error"].max() < 0.001
    y = a["score"].reshape(len(rr), -1, len(keys), 7)
    return rr, a, keys, y


def select(tag):
    rr, a, keys, y = load(tag)
    scores = {}
    for method in ["plain", "cross"]:
        if tag == "cal" and method == "cross":
            continue
        for j in range(6):
            for t in ["static", "prefix", "variance"]:
                ix = [keys.index(f"{method}_{seed}_{j}_{t}_0.05") for seed in range(3)]
                scores[f"{method}_{j}_{t}"] = float(
                    y[:, : 3 if tag == "cal" else None, ix, 0].mean()
                )
    best = max(scores, key=scores.get)
    dump(
        X / f"select_{tag}.json",
        dict(
            best=best, means=scores, n=len(rr), reps=3 if tag == "cal" else y.shape[1]
        ),
    )
    print(tag, best, scores[best])


if __name__ == "__main__":
    select(sys.argv[1])
