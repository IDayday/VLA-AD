"""Literal indexing check using traces kept private. No model scoring or fitted thresholds."""
import argparse, json, os
from pathlib import Path
import numpy as np
from compare import root, group


def check(folder, record):
    with np.load(folder / "private.npz") as r:
        y = {t: r[t] for t in ("row", "pi", "score", "F", "fold", "turn")}
    for turn, stratum in enumerate(["natural", "turn"]):
        expect = record[stratum]
        logtable = {}
        switch = fail = both = none = rescued = new_failure = keep = next_ = 0
        for i in range(len(y["row"])):
            if y["turn"][i] != turn or y["fold"][i] != 2:
                continue
            prob = y["pi"][i]
            order = sorted(range(8), key=lambda j: (-prob[j], j))
            scores = y["score"][i, :, 0] * y["F"][i]
            feedback = [
                np.mean([scores[81 + 8 * h + j] for h in range(8)]) for j in range(8)
            ]
            # Float32 storage can round averaged utilities. Each row is first checked against the vectorized arithmetic.
            k = max(order, key=feedback.__getitem__)
            switch += int(k != order[0])
            for j in (0, 1):
                F = y["F"][i, j * 8 : (j + 1) * 8]
                top = order[0]
                if not F[top]:
                    fail += 1
                    both += int(F.any())
                    none += int(not F.any())
                    rescued += int(F[k])
                    keep += int(y["F"][i, 8 * (1 - j) + top])
                    next_ += int(y["F"][i, 8 * (1 - j) + order[1]])
                elif not F[k]:
                    new_failure += 1
                tag = group[y["row"][i]]
                a = scores[8 * j : 8 * j + 8]
                logtable.setdefault(tag, []).append([a[top], a[k], max(a)])
        obs = expect["counts"]
        for key, v in dict(
            switch_frames=switch,
            selected_fail=fail,
            other_available=both,
            none=none,
            rescued=rescued,
            new_failure=new_failure,
            retry_success_same=keep,
            retry_success_second=next_,
        ).items():
            assert v == obs[key], (stratum, key, v, obs[key])
        vals = np.mean(
            [np.asarray(logtable[k], float).mean(0) for k in logtable], axis=0
        )
        for k, raw in zip(["observed", "feedback", "oracle"], vals):
            assert abs(expect["control"][k]["R"]["estimate"] - raw) < 1.0e-6


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("epoch", type=int)
    ap.add_argument("dest", type=Path)
    args = ap.parse_args()
    for a in ["D0-19", "D10-19", "high-D0-19"]:
        old = root if not a.startswith("high-") else Path(os.environ["QROOT"])
        check(
            old / "curves" / str(args.epoch) / a.removeprefix("high-"),
            json.loads((args.dest / (a + ".json")).read_text()),
        )
        print("OK", a, "source logs, switch, independent queries, counts")
