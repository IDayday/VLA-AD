"""Fit one supplemental P2 allocation rule, using training OOF rows only."""
from assemble import *
import csv


def rates(pr, calibration):
    return np.array(
        [
            b["values"][np.searchsorted(b["breaks"], q, side="right")]
            for b, q in zip(calibration, pr)
        ]
    )


def quota(pr, calibration, threshold=0.1):
    p = rates(pr, calibration)
    feasible = p >= threshold
    if not feasible.any():
        return mf.allocate(pr), True
    slots = feasible.astype(int)
    while slots.sum() < 16:
        merit = np.where(feasible, p * (1 - p) ** slots, -1.0)
        slots[merit.argmax()] += 1
    return np.repeat(np.arange(8), slots), False


def estimates(v, outcome, minimum=50):
    # Presorted probability bins. Merge small contiguous buckets left to right, last into predecessor.
    bounds = [0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 1.01]
    boxes = []
    prior = np.zeros(len(v), bool)
    for edge in bounds:
        take = (v < edge) & ~prior
        if take.sum() >= minimum:
            boxes.append([edge, int(take.sum()), int(outcome[take].sum())])
            prior |= take
    if (~prior).any():
        if not boxes:
            raise ValueError("insufficient calibration")
        boxes[-1][1] += int((~prior).sum())
        boxes[-1][2] += int(outcome[~prior].sum())
    return dict(
        breaks=[b[0] for b in boxes[:-1]],
        counts=[b[1] for b in boxes],
        hits=[b[2] for b in boxes],
        values=[b[2] / b[1] for b in boxes],
    )


def fit():
    rows = []
    cost = []
    for j in range(8):
        d = work / f"crossfit-{j}"
        rows.append(dict(np.load(d / "held.npz")))
        a = read(d / "run.json")
        a.update(
            router_hash=sha(d / "route.pt"),
            adapter_hash=sha(d / "adapter-8.pt"),
            learning=[
                json.loads(x) for x in (d / "learning.jsonl").read_text().splitlines()
            ],
        )
        cost.append(a)

    def take(k):
        return np.concatenate([r[k] for r in rows])

    assert np.array_equal(np.sort(take("ids")), np.arange(718))
    y = take("y")
    p = take("prob")
    sel = take("selected")
    curve = take("curve")
    model = [estimates(v, s) for v, s in zip(p.T, y.T)]
    fitted = np.stack([rates(q, model) for q in p])
    phat = fitted[np.arange(len(sel)), sel]
    result = []
    for k in ["all", *range(8)]:
        mask = sel == k if k != "all" else np.ones(len(sel), bool)
        result.append(
            dict(
                label=k,
                n=int(mask.sum()),
                empirical=curve[mask][:, [0, 1, 3, 7, 15]].mean(0),
                predicted=[
                    (1 - (1 - phat[mask]) ** i).mean() for i in [1, 2, 4, 8, 16]
                ],
            )
        )
    write(
        release / "calibration.json",
        dict(folds=cost, curve=result, threshold=0.1, minimum=50, model=model),
    )
    print(result[0], sum(c["requests"] for c in cost))


if __name__ == "__main__":
    fit()


def empirical(pr, calibration, table, threshold=0.10):
    p = rates(pr, calibration)
    valid = p >= threshold
    if not valid.any():
        return mf.allocate(pr)
    bins = (p >= 0.2).astype(int)
    n = valid.astype(int)
    while n.sum() < 16:
        utility = np.array([table[b]["marginal"][i] for b, i in zip(bins, n)])
        best = sorted(np.flatnonzero(valid), key=lambda i: (-utility[i], -p[i], i))[0]
        n[best] += 1
    return np.repeat(np.arange(8), n)
